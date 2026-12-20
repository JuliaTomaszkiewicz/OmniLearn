"""PET_lhcHI: score-based diffusion model for heavy-ion events.

Provenance: written by R. Sadek (baseline commit ff911ea, scripts/PET_lhcHI.py),
adapted from upstream OmniLearn's PET_eicpythia.py. Thesis-team changes since
ff911ea: normalisation constants and feature indices taken from the loader
(`norm`), so that the psi_2 loss uses the right columns.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Input
from tensorflow.keras.models import Model

from .._upstream.PET import PET, FourierProjection
from .._upstream.layers import LayerScale
from ..data.loader import revert_npart

# import horovod.tensorflow as hvd
from tqdm import tqdm


class PET_lhcHI(keras.Model):
    """Score based generative model"""

    def __init__(
        self,
        num_feat,
        num_jet,
        num_classes=1,
        num_part=150,
        feature_drop=0.1,
        projection_dim=128,
        local=True,
        K=5,
        num_local=2,
        num_layers=8,
        num_class_layers=2,
        num_heads=4,
        drop_probability=0.0,
        simple=False,
        layer_scale=True,
        layer_scale_init=1e-5,
        talking_head=False,
        mode="generator",
        fine_tune=False,
        model_name=None,
        lambda_psi=0,
        norm=None,
    ):
        super(PET_lhcHI, self).__init__()

        self.num_feat = num_feat
        self.num_jet = num_jet
        self.num_classes = num_classes
        self.max_part = num_part
        self.projection_dim = projection_dim
        self.layer_scale_init = layer_scale_init
        self.num_steps = 500
        self.ema = 0.999
        self.shape = (-1, 1, 1)

        self.model_part = PET(
            num_feat=num_feat,
            num_jet=num_jet,
            num_classes=num_classes,
            local=local,
            K=K,
            num_layers=num_layers,
            drop_probability=drop_probability,
            simple=simple,
            layer_scale=layer_scale,
            talking_head=talking_head,
            mode=mode,
        )

        if fine_tune:
            assert model_name is not None, (
                "ERROR: Model name is necessary if fine tune is on"
            )
            self.model_part.load_weights(model_name, by_name=True, skip_mismatch=True)

        self.body = self.model_part.ema_body
        self.head = self.model_part.ema_generator_head

        # Transformation applied to conditional inputs
        inputs_time = Input((1))
        inputs_cond = Input((self.num_classes))
        inputs_jet = Input((self.num_jet))
        inputs_mask = Input((None, 1))
        inputs_features = Input(shape=(None, num_feat))
        inputs_points = Input(shape=(None, 2))

        output_body = self.body(
            [inputs_features, inputs_points, inputs_mask, inputs_time]
        )
        outputs_head = self.head(
            [output_body, inputs_jet, inputs_mask, inputs_time, inputs_cond]
        )
        outputs = inputs_mask * outputs_head

        self.model_part = keras.Model(
            inputs=[
                inputs_features,
                inputs_points,
                inputs_mask,
                inputs_jet,
                inputs_time,
                inputs_cond,
            ],
            outputs=outputs,
        )

        outputs = self.Resnet(
            inputs_jet,
            inputs_time,
            inputs_cond,
            num_layer=3,
            mlp_dim=2 * self.projection_dim,
        )

        self.model_jet = Model(
            inputs=[inputs_jet, inputs_time, inputs_cond], outputs=outputs
        )

        self.ema_jet = keras.models.clone_model(self.model_jet)
        self.ema_body = keras.models.clone_model(self.body)
        self.ema_head = keras.models.clone_model(self.head)

        # self.ema_part = keras.models.clone_model(self.model_part)
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.loss_part_tracker = keras.metrics.Mean(name="part")
        self.loss_jet_tracker = keras.metrics.Mean(name="jet")

        self.lambda_psi = float(lambda_psi)
        self.psi_tcut = 0.5

        self.loss_psi_tracker = keras.metrics.Mean(name="loss_psi")

        self._part_mean = tf.constant(
            [0.0, -0.48153, 0.0, 0.37967, 0.00011, -0.00066], tf.float32
        )
        self._part_std = tf.constant(
            [1.81338, 1.06327, 1.16277, 0.42194, 1.16350, 1.81384], tf.float32
        )

        self._jet_mean = tf.constant(
            [
                0.37158,
                979.75843,
                0.11923,
                0.94407,
                -0.00005,
                0.01649,
                9.63325,
                614.26108,
                139.92031,
                -0.00024,
                2580.53451,
            ],
            tf.float32,
        )
        self._jet_std = tf.constant(
            [
                0.04027,
                957.18324,
                34.26750,
                34.34513,
                0.13243,
                0.90496,
                3.72294,
                730.62332,
                124.46002,
                0.13830,
                2496.26410,
            ],
            tf.float32,
        )
        self._pT_idx, self._phi_idx, self._ep_idx = 3, 5, 5
        if norm is not None:
            self._pT_idx = norm["part_names"].index("pT")
            self._phi_idx = norm["part_names"].index("phi")
            self._ep_idx = norm["jet_names"].index("ep_angle")
            self._part_mean = tf.constant(norm["mean_part"], tf.float32)
            self._part_std = tf.constant(norm["std_part"], tf.float32)
            self._jet_mean = tf.constant(norm["mean_jet"], tf.float32)
            self._jet_std = tf.constant(norm["std_jet"], tf.float32)

    @property
    def metrics(self):
        """List of the model's metrics.
        We make sure the loss tracker is listed as part of `model.metrics`
        so that `fit()` and `evaluate()` are able to `reset()` the loss tracker
        at the start of each epoch and at the start of an `evaluate()` call.
        """
        trackers = [self.loss_tracker, self.loss_part_tracker, self.loss_jet_tracker]
        if self.lambda_psi > 0:
            trackers.append(self.loss_psi_tracker)
        return trackers

    def compile(self, body_optimizer, head_optimizer):
        super(PET_lhcHI, self).compile(
            experimental_run_tf_function=False,
            weighted_metrics=[],
            # run_eagerly=True
        )
        self.body_optimizer = body_optimizer
        self.optimizer = head_optimizer

    def Resnet(
        self,
        inputs,
        inputs_time,
        labels,
        num_layer=3,
        mlp_dim=128,
        dropout=0.1,
    ):

        def resnet_dense(input_layer, hidden_size, nlayers=2):
            x = input_layer
            residual = layers.Dense(hidden_size)(x)
            for _ in range(nlayers):
                x = layers.Dense(hidden_size, activation="swish")(x)
                x = layers.Dropout(dropout)(x)
            x = LayerScale(self.layer_scale_init, hidden_size)(x)
            return residual + x

        time = FourierProjection(inputs_time, self.projection_dim)
        cond_token = layers.Dense(self.projection_dim)(labels)
        cond_token = layers.Dense(2 * self.projection_dim, activation="gelu")(
            cond_token + time
        )
        scale, shift = tf.split(cond_token, 2, -1)

        layer = layers.Dense(self.projection_dim, activation="swish")(inputs)
        # layer = layers.LayerNormalization(epsilon=1e-6)(layer)
        layer = layer * (1.0 + scale) + shift

        for _ in range(num_layer - 1):
            layer = layers.LayerNormalization(epsilon=1e-6)(layer)
            layer = resnet_dense(layer, mlp_dim)

        layer = layers.LayerNormalization(epsilon=1e-6)(layer)
        outputs = layers.Dense(self.num_jet, kernel_initializer="zeros")(layer)

        return outputs

    def prior_sde(self, dimensions):
        return tf.random.normal(dimensions, dtype=tf.float32)

    def psi2_loss_from_x0(
        self,
        x0_pred,
        jet,
        mask_b,
        pT_idx=3,
        phi_idx=5,
        ep_idx=5,
        eps=1e-6,
        min_sumpt=10,
        min_n=50,
        min_qnorm=1e-3,
        reduce=True,
    ):
        m = tf.cast(mask_b, tf.float32)

        pT = (
            tf.cast(x0_pred[:, :, pT_idx], tf.float32) * self._part_std[pT_idx]
            + self._part_mean[pT_idx]
        )
        phi = (
            tf.cast(x0_pred[:, :, phi_idx], tf.float32) * self._part_std[phi_idx]
            + self._part_mean[phi_idx]
        )
        pT = tf.nn.relu(pT)

        n_valid = tf.reduce_sum(m, axis=1)
        sumpt = tf.reduce_sum(pT * m, axis=1)

        Qx = tf.reduce_sum(pT * m * tf.cos(2 * phi), axis=1)
        Qy = tf.reduce_sum(pT * m * tf.sin(2 * phi), axis=1)

        qnorm = tf.sqrt(Qx * Qx + Qy * Qy)

        ok = tf.logical_and(
            n_valid >= tf.cast(min_n, tf.float32),
            tf.logical_and(
                sumpt >= tf.cast(min_sumpt, tf.float32),
                qnorm >= tf.cast(min_qnorm, tf.float32),
            ),
        )
        ok_f = tf.cast(ok, tf.float32)

        denom = qnorm + eps
        ux = Qx / denom
        uy = Qy / denom

        psi_true = (
            tf.cast(jet[:, ep_idx], tf.float32) * self._jet_std[ep_idx]
            + self._jet_mean[ep_idx]
        )
        uxt = tf.cos(2 * psi_true)
        uyt = tf.sin(2 * psi_true)

        cos2d = ux * uxt + uy * uyt
        l_evt = (1 - cos2d) * ok_f

        if reduce:
            denom_ok = tf.maximum(tf.reduce_sum(ok_f), 1)
            return tf.reduce_sum(l_evt) / denom_ok
        return l_evt

    def train_step(self, inputs):
        x, y = inputs

        batch_size = tf.shape(x["input_jet"])[0]

        mask_b = tf.cast(x["input_mask"] > 0, tf.bool)
        mask_bf = mask_b[:, :, None]

        feat = tf.cast(x["input_features"], tf.float32)
        jet = tf.cast(x["input_jet"], tf.float32)

        with tf.GradientTape(persistent=True) as tape:
            t = tf.random.uniform(
                (batch_size, 1), minval=1e-3, maxval=1 - 1e-3, dtype=tf.float32
            )

            logsnr, alpha, sigma = self.get_logsnr_alpha_sigma(t)

            feat = tf.where(mask_bf, feat, 0)

            eps = tf.random.normal(tf.shape(feat), dtype=tf.float32)
            eps = tf.where(mask_bf, eps, 0)

            perturbed_x = alpha[:, None] * feat + eps * sigma[:, None]

            part_in = tf.where(mask_bf, perturbed_x, 0)
            geom_in = tf.where(mask_bf, perturbed_x[:, :, :2], 0)

            P = tf.shape(feat)[1]
            F = tf.shape(feat)[2]

            v_pred_part = self.model_part(
                [part_in, geom_in, x["input_mask"], jet, t, y]
            )

            v_pred_part = tf.reshape(
                tf.cast(v_pred_part, tf.float32), (batch_size, P, F)
            )
            v_pred_part = tf.where(mask_bf, v_pred_part, 0)

            v_part = alpha[:, None] * eps - sigma[:, None] * feat

            diff = tf.where(mask_bf, v_part - v_pred_part, 0)
            num = tf.reduce_sum(tf.square(diff))
            den = tf.reduce_sum(tf.cast(x["input_mask"], tf.float32))
            den = tf.maximum(den, 1)

            loss_part = num / den

            loss_psi = tf.constant(0, tf.float32)

            if self.lambda_psi > 0:
                x0_pred = alpha[:, None] * part_in - sigma[:, None] * v_pred_part
                x0_pred = tf.where(mask_bf, x0_pred, 0)
                use_t = tf.cast(t[:, 0] < self.psi_tcut, tf.float32)

                l_evt = self.psi2_loss_from_x0(
                    x0_pred=x0_pred,
                    jet=jet,
                    mask_b=mask_b,
                    pT_idx=self._pT_idx,
                    phi_idx=self._phi_idx,
                    ep_idx=self._ep_idx,
                    min_sumpt=10,
                    min_n=50,
                    reduce=False,
                )

                denom_psi = tf.maximum(tf.reduce_sum(use_t), 1)
                loss_psi = tf.reduce_sum(use_t * l_evt) / denom_psi

            loss_part = loss_part + self.lambda_psi * loss_psi

            # Jet model
            eps_jet = tf.random.normal((batch_size, self.num_jet), dtype=tf.float32)
            perturbed_jet = alpha * jet + sigma * eps_jet
            v_pred_jet = tf.cast(self.model_jet([perturbed_jet, t, y]), tf.float32)

            v_jet = alpha * eps_jet - sigma * jet
            loss_jet = tf.reduce_mean(tf.square(v_pred_jet - v_jet))

            loss = loss_jet + loss_part

        self.body_optimizer.minimize(
            loss_part, self.body.trainable_variables, tape=tape
        )
        trainable_vars = (
            self.model_jet.trainable_variables + self.head.trainable_variables
        )
        self.optimizer.minimize(loss, trainable_vars, tape=tape)

        self.loss_tracker.update_state(loss)
        self.loss_part_tracker.update_state(loss_part)
        self.loss_jet_tracker.update_state(loss_jet)

        self.loss_psi_tracker.update_state(loss_psi)

        for weight, ema_weight in zip(self.model_jet.weights, self.ema_jet.weights):
            ema_weight.assign(self.ema * ema_weight + (1 - self.ema) * weight)

        for weight, ema_weight in zip(self.head.weights, self.ema_head.weights):
            ema_weight.assign(self.ema * ema_weight + (1 - self.ema) * weight)

        for weight, ema_weight in zip(self.body.weights, self.ema_body.weights):
            ema_weight.assign(self.ema * ema_weight + (1 - self.ema) * weight)

        return {m.name: m.result() for m in self.metrics}

    def test_step(self, inputs):
        x, y = inputs
        batch_size = tf.shape(x["input_jet"])[0]

        mask_b = tf.cast(x["input_mask"] > 0, tf.bool)
        mask_bf = mask_b[:, :, None]

        feat = tf.cast(x["input_features"], tf.float32)
        jet = tf.cast(x["input_jet"], tf.float32)

        t = tf.random.uniform(
            (batch_size, 1), minval=1e-3, maxval=1 - 1e-3, dtype=tf.float32
        )
        logsnr, alpha, sigma = self.get_logsnr_alpha_sigma(t)

        feat = tf.where(mask_bf, feat, 0)

        eps = tf.random.normal(tf.shape(feat), dtype=tf.float32)
        eps = tf.where(mask_bf, eps, 0)

        perturbed_x = alpha[:, None] * feat + sigma[:, None] * eps

        part_in = tf.where(mask_bf, perturbed_x, 0)
        geom_in = tf.where(mask_bf, perturbed_x[:, :, :2], 0)
        P = tf.shape(feat)[1]
        F = tf.shape(feat)[2]

        v_pred_part = self.model_part(
            [part_in, geom_in, x["input_mask"], x["input_jet"], t, y]
        )

        v_pred_part = tf.reshape(tf.cast(v_pred_part, tf.float32), (batch_size, P, F))
        v_pred_part = tf.where(mask_bf, v_pred_part, 0)

        v_part = alpha[:, None] * eps - sigma[:, None] * feat
        diff = tf.where(mask_bf, v_part - v_pred_part, 0)

        num = tf.reduce_sum(tf.square(diff))
        den = tf.reduce_sum(tf.cast(x["input_mask"], tf.float32))
        den = tf.maximum(den, 1)
        loss_part = num / den

        loss_psi = tf.constant(0, tf.float32)

        if self.lambda_psi > 0:
            x0_pred = alpha[:, None] * part_in - sigma[:, None] * v_pred_part
            x0_pred = tf.where(mask_bf, x0_pred, 0)

            use_t = tf.cast(t[:, 0] < self.psi_tcut, tf.float32)

            l_evt = self.psi2_loss_from_x0(
                x0_pred=x0_pred,
                jet=jet,
                mask_b=mask_b,
                pT_idx=self._pT_idx,
                phi_idx=self._phi_idx,
                ep_idx=self._ep_idx,
                min_sumpt=10,
                min_n=50,
                reduce=False,
            )

            denom_psi = tf.maximum(tf.reduce_sum(use_t), 1)
            loss_psi = tf.reduce_sum(use_t * l_evt) / denom_psi

        loss_part = loss_part + self.lambda_psi * loss_psi

        # Jet model
        eps_jet = tf.random.normal((batch_size, self.num_jet), dtype=tf.float32)
        perturbed_jet = alpha * jet + sigma * eps_jet
        v_pred_jet = tf.cast(self.model_jet([perturbed_jet, t, y]), tf.float32)

        v_jet = alpha * eps_jet - sigma * jet
        loss_jet = tf.reduce_mean(tf.square(v_pred_jet - v_jet))

        loss = loss_jet + loss_part

        self.loss_tracker.update_state(loss)
        self.loss_part_tracker.update_state(loss_part)
        self.loss_jet_tracker.update_state(loss_jet)
        self.loss_psi_tracker.update_state(loss_psi)

        return {m.name: m.result() for m in self.metrics}

    def call(self, x):
        return self.model(x)

    def generate(self, cond, nsplit=2, jets=None, use_tqdm=False):
        jet_info = []
        part_info = []

        if jets is not None:
            jet_split = np.array_split(jets, nsplit)

        splits = np.array_split(cond, nsplit)

        for i, split in (
            tqdm(enumerate(splits), total=len(splits), desc="Processing Splits")
            if use_tqdm
            else enumerate(splits)
        ):
            if jets is not None:
                jet = jet_split[i]
            else:
                jet = self.DDPMSampler(
                    split,
                    self.ema_jet,
                    data_shape=[split.shape[0], self.num_jet],
                    w=0.0,
                    num_steps=512,
                    const_shape=[-1, 1],
                ).numpy()

            jet_info.append(jet)

            nparts = np.expand_dims(
                np.clip(
                    revert_npart(jet[:, -1], name=str(self.max_part)),
                    1,
                    self.max_part,
                ),
                -1,
            )  # 5 is the minimum in the datasets used for training

            mask = np.expand_dims(
                np.tile(np.arange(self.max_part), (nparts.shape[0], 1))
                < np.tile(nparts, (1, self.max_part)),
                -1,
            )

            assert (
                np.sum(
                    np.sum(mask.reshape(mask.shape[0], -1), -1, keepdims=True) - nparts
                )
                == 0
            ), "ERROR: Particle mask does not match the expected number of particles"

            parts = self.DDPMSampler(
                split,
                [self.ema_body, self.ema_head],
                data_shape=[split.shape[0], self.max_part, self.num_feat],
                jet=jet,
                num_steps=self.num_steps,
                const_shape=self.shape,
                w=0.0,
                mask=mask.astype(np.float32),
            ).numpy()
            part_info.append(parts * mask)
        return np.concatenate(part_info), np.concatenate(jet_info)

    def logsnr_schedule_cosine(self, t, logsnr_min=-20.0, logsnr_max=20.0):
        b = tf.math.atan(tf.exp(-0.5 * logsnr_max))
        a = tf.math.atan(tf.exp(-0.5 * logsnr_min)) - b
        return -2.0 * tf.math.log(tf.math.tan(a * tf.cast(t, tf.float32) + b))

    def get_logsnr_alpha_sigma(self, time, shape=None):
        logsnr = self.logsnr_schedule_cosine(time)
        alpha = tf.sqrt(tf.math.sigmoid(logsnr))
        sigma = tf.sqrt(tf.math.sigmoid(-logsnr))

        if shape is not None:
            alpha = tf.reshape(alpha, shape)
            sigma = tf.reshape(sigma, shape)
            logsnr = tf.reshape(logsnr, shape)

        return logsnr, tf.cast(alpha, tf.float32), tf.cast(sigma, tf.float32)

    @tf.function
    def second_order_correction(
        self,
        time_step,
        x,
        pred_images,
        pred_noises,
        alphas,
        sigmas,
        w,
        cond,
        model,
        jet=None,
        mask=None,
        num_steps=100,
        second_order_alpha=0.5,
        shape=None,
    ):
        step_size = 1.0 / num_steps
        t = time_step - second_order_alpha * step_size
        logsnr, alpha_signal_rates, alpha_noise_rates = self.get_logsnr_alpha_sigma(
            t, shape=shape
        )
        alpha_noisy_images = (
            alpha_signal_rates * pred_images + alpha_noise_rates * pred_noises
        )

        if jet is None:
            v = model([alpha_noisy_images, t, cond], training=False)
            # - w*model([alpha_noisy_images,t,tf.zeros_like(cond)],training=False)
        else:
            alpha_noisy_images *= mask
            model_body, model_head = model
            v = self.evaluate_models(
                model_head, model_body, alpha_noisy_images, jet, mask, t, cond, w
            )

        alpha_pred_noises = (
            alpha_noise_rates * alpha_noisy_images + alpha_signal_rates * v
        )
        # linearly combine the two noise estimates
        pred_noises = (1.0 - 1.0 / (2.0 * second_order_alpha)) * pred_noises + 1.0 / (
            2.0 * second_order_alpha
        ) * alpha_pred_noises

        mean = (x - sigmas * pred_noises) / alphas
        eps = pred_noises

        return mean, eps

    def evaluate_models(self, head, body, x, jet, mask, t, cond, w=0.0):
        x_in = mask * x
        v = body([x_in, x[:, :, :2], mask, t], training=False)
        v = head([v, jet, mask, t, cond], training=False)
        return mask * v

    @tf.function
    def DDPMSampler(
        self,
        cond,
        model,
        data_shape=None,
        const_shape=None,
        jet=None,
        w=0.1,
        num_steps=100,
        mask=None,
    ):
        """Generate samples from score-based models with DDPM method.

        Args:
        cond: Conditional input
        model: Trained score model to use
        data_shape: Format of the data
        const_shape: Format for constants, should match the data_shape in dimensions
        jet: input jet conditional information if used
        mask: particle mask if used

        Returns:
        Samples.
        """

        batch_size = cond.shape[0]
        x = self.prior_sde(data_shape)

        prev_pred_noises = []  # only required for multistep sampling
        for time_step in tf.range(num_steps, 0, delta=-1):
            t = tf.ones((batch_size, 1), dtype=tf.int32) * time_step / num_steps
            logsnr, alpha, sigma = self.get_logsnr_alpha_sigma(t, shape=const_shape)
            logsnr_, alpha_, sigma_ = self.get_logsnr_alpha_sigma(
                tf.ones((batch_size, 1), dtype=tf.int32) * (time_step - 1) / num_steps,
                shape=const_shape,
            )
            if jet is None:
                v = model([x, t, cond], training=False)
            else:
                x *= mask
                model_body, model_head = model
                v = self.evaluate_models(
                    model_head, model_body, x, jet, mask, t, cond, w
                )

            mean = alpha * x - sigma * v
            eps = v * alpha + x * sigma
            mean, eps = self.second_order_correction(
                t,
                x,
                mean,
                eps,
                alpha,
                sigma,
                w,
                cond,
                model,
                jet,
                mask,
                num_steps=num_steps,
                shape=const_shape,
            )

            x = alpha_ * mean + sigma_ * eps
        return mean

    def multistep_correction(
        self, noisy_images, signal_rates, noise_rates, prev_pred_noises, num_multisteps
    ):
        # Adams-Bashforth multistep method
        # https://en.wikipedia.org/wiki/Linear_multistep_method#Adams%E2%80%93Bashforth_methods
        # based on https://arxiv.org/abs/2202.09778

        # linearly combine previous noise estimates
        # doing this with the image component leads to identical results
        pred_noises = tf.reduce_sum(
            self.multistep_coefficients[len(prev_pred_noises) - 1]
            * tf.stack(prev_pred_noises, axis=0),
            axis=0,
        )
        if len(prev_pred_noises) == num_multisteps:
            # remove oldest noise estimate
            prev_pred_noises.pop(0)

        # recalculate component estimates

        pred_images = (noisy_images - noise_rates * pred_noises) / signal_rates
        return pred_images, pred_noises
