import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ParcelaEnv(gym.Env):
    """
    Entorno de Gymnasium: Parcela agrícola con simulación diaria de humedad y lluvia.

    Espacio de Observación (Discrete(10)):
        estado = humedad * 2 + pronostico_lluvia
        - Humedad (0..4): 0=muy seca, 1=seca, 2=óptima, 3=húmeda, 4=encharcada
        - Pronóstico de lluvia (0..1): 0=no, 1=sí

    Espacio de Acciones (Discrete(3)):
        - 0: No regar (0 unidades de agua)
        - 1: Riego ligero (+1 nivel de humedad, 1 unidad de agua)
        - 2: Riego fuerte (+2 niveles de humedad, 2 unidades de agua)

    Recompensa por paso:
        - +10 por humedad óptima (nivel 2)
        - -5 por estrés hídrico (niveles 0 y 1)
        - -8 por encharcamiento (nivel 4)
        - -2 por cada unidad de agua usada
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 4}

    HUMEDAD_LABELS = {
        0: "muy seca",
        1: "seca",
        2: "óptima",
        3: "húmeda",
        4: "encharcada",
    }

    def __init__(self, max_steps: int = 30, render_mode: str = None):
        super().__init__()
        self.max_steps = max_steps
        self.render_mode = render_mode

        self.observation_space = spaces.Discrete(10)
        self.action_space = spaces.Discrete(3)

        self.humedad = 2
        self.pronostico_lluvia = 0
        self.current_step = 0

    def _encode_state(self) -> int:
        return int(self.humedad * 2 + self.pronostico_lluvia)

    def _decode_state(self, state: int):
        humedad = state // 2
        pronostico = state % 2
        return humedad, pronostico

    def _sample_forecast(self) -> int:
        return int(self.np_random.choice([0, 1], p=[0.7, 0.3]))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.humedad = int(self.np_random.choice([0, 1, 2, 3, 4], p=[0.2, 0.25, 0.3, 0.15, 0.1]))
        self.pronostico_lluvia = self._sample_forecast()
        return self._encode_state(), self._get_info()

    def _get_info(self, agua_usada: int = 0, llovio: bool = False):
        return {
            "step": self.current_step,
            "humedad": self.humedad,
            "humedad_label": self.HUMEDAD_LABELS[self.humedad],
            "pronostico_lluvia": self.pronostico_lluvia,
            "agua_usada": agua_usada,
            "llovio": llovio,
        }

    def step(self, action: int):
        assert self.action_space.contains(action), f"Acción inválida: {action}"
        self.current_step += 1

        # 1. Aplicar acción de riego y contabilizar agua usada
        if action == 0:  # No regar
            agua_usada = 0
            delta_riego = 0
        elif action == 1:  # Riego ligero
            agua_usada = 1
            delta_riego = 1
        elif action == 2:  # Riego fuerte
            agua_usada = 2
            delta_riego = 2

        self.humedad = int(np.clip(self.humedad + delta_riego, 0, 4))

        # 2. Lluvia ocasional (condicionada al pronóstico) y evaporación natural
        prob_lluvia = 0.75 if self.pronostico_lluvia == 1 else 0.15
        llovio = bool(self.np_random.random() < prob_lluvia)
        if llovio:
            incremento_lluvia = int(self.np_random.choice([1, 2], p=[0.7, 0.3]))
            self.humedad = int(np.clip(self.humedad + incremento_lluvia, 0, 4))

        # Evaporación diaria natural
        if self.np_random.random() < 0.40:
            self.humedad = int(np.clip(self.humedad - 1, 0, 4))

        # 3. Calcular recompensa según reglas exactas
        reward = -2.0 * agua_usada

        if self.humedad == 2:  # Humedad óptima
            reward += 10.0
        elif self.humedad in (0, 1):  # Estrés hídrico
            reward -= 5.0
        elif self.humedad == 4:  # Encharcamiento
            reward -= 8.0
        # Nivel 3 (húmeda): sin bonificación de +10 ni penalización severa

        # Preparar pronóstico para el siguiente día
        self.pronostico_lluvia = self._sample_forecast()

        terminated = False
        truncated = self.current_step >= self.max_steps

        return (
            self._encode_state(),
            float(reward),
            terminated,
            truncated,
            self._get_info(agua_usada=agua_usada, llovio=llovio),
        )

    def render(self):
        lluvia_txt = "Sí" if self.pronostico_lluvia == 1 else "No"
        out = (
            f"Día {self.current_step}/{self.max_steps} | "
            f"Humedad: {self.humedad} ({self.HUMEDAD_LABELS[self.humedad]}) | "
            f"Pronóstico lluvia: {lluvia_txt}"
        )
        if self.render_mode == "ansi":
            return out
        print(out)