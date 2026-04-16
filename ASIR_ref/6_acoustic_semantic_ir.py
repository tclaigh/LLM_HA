"""
═══════════════════════════════════════════════════════════════════════════════
Acoustic Semantic IR (ASIR) — Full 7-Layer Implementation
Using DSPy + GEPA for Hearing Aid Scenario

場景：72 歲的李伯伯戴著智慧助聽器，12:15 在菜市場買菜
核心時刻：攤販在說價錢，四周多人交談，偶有金屬碰撞聲

每一層都標註：
  [PRIM] = Primitive（不可再分解的原子操作）
  [COMP] = Composite（由 Primitive 組合而成）
  BACKEND: deterministic | LLM | LLM+physics
═══════════════════════════════════════════════════════════════════════════════
"""

import dspy
import numpy as np
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


# ═══════════════════════════════════════════════════════════════════════════
# 型別系統 (Semantic Type System)
# 每個語義型別都帶有 confidence 和 alternatives —— 這是 LLVM 型別系統沒有的
# ═══════════════════════════════════════════════════════════════════════════

# --- 第一層：物理感測型別 (完全確定性) ---
class RawSignal(BaseModel):
    """多聲道原始音訊信號 — 確定性型別，無不確定性"""
    samples: list[list[float]] = Field(desc="[channels][samples] PCM 數值")
    sample_rate: int = Field(default=16000, desc="取樣率 Hz")
    n_channels: int = Field(default=2, desc="麥克風數量")
    duration_ms: float = Field(desc="信號持續時間（毫秒）")


# --- 第二層：信號處理型別 (完全確定性) ---
class DSPParameterSet(BaseModel):
    """DSP 處理參數 — 由策略層翻譯而來的確定性參數"""
    filter_coeffs: list[float] = Field(desc="FIR 濾波器係數")
    beam_weights: list[float] = Field(desc="波束成形權重")
    noise_mask: list[float] = Field(desc="頻域噪音遮罩")
    compression_ratio: float = Field(desc="動態壓縮比")
    attack_ms: float = Field(desc="壓縮器 attack time (ms)")
    release_ms: float = Field(desc="壓縮器 release time (ms)")


# --- 第三層：聲學特徵型別 (確定性) ---
class AcousticFeatures(BaseModel):
    """聲學特徵向量 — 由確定性演算法提取"""
    mfcc_summary: str = Field(desc="MFCC 特徵的文字摘要（供 LLM 理解）")
    snr_db: float = Field(desc="估計信噪比 (dB)")
    rt60_s: float = Field(desc="估計混響時間 (秒)")
    pitch_hz: Optional[float] = Field(desc="估計基頻 (Hz)，無語音時為 None")
    n_active_sources: int = Field(desc="估計活躍聲源數量")
    spectral_centroid_hz: float = Field(desc="頻譜重心 (Hz)")
    energy_db: float = Field(desc="信號能量 (dB SPL)")
    temporal_pattern: str = Field(desc="時域模式描述：stationary/impulsive/modulated")


# ═══════════ SEMANTIC BOUNDARY（Shannon 切割修復點）═══════════

# --- 第四層：感知描述型別 (統計性 — 帶 confidence) ---
class NoiseSource(BaseModel):
    type: str = Field(desc="噪音類型，如 '多人交談聲' '金屬碰撞'")
    direction: str = Field(desc="方向描述，如 '四周環繞' '右前方'")
    temporal: str = Field(desc="時間模式：持續/間歇/偶發")
    severity: str = Field(desc="感知嚴重程度：mild/moderate/severe")

class SpeechInfo(BaseModel):
    n_speakers: int = Field(desc="估計說話者數量")
    target_speaker_direction: str = Field(desc="目標說話者方向")
    target_speaker_distance: str = Field(desc="估計距離：近/中/遠")
    intelligibility: str = Field(desc="可懂度：clear/slightly_masked/heavily_masked/inaudible")

class PerceptualDescription(BaseModel):
    """感知描述 — 語義邊界以上的第一個型別，帶 confidence"""
    noise_sources: list[NoiseSource] = Field(desc="辨識到的噪音源列表")
    speech: SpeechInfo = Field(desc="語音相關資訊")
    environment_type: str = Field(desc="環境類型，如 '室內菜市場'")
    acoustic_character: str = Field(desc="聲學特性描述")
    confidence: float = Field(desc="整體信心度 [0,1]")


# --- 第五層：場景理解型別 ---
class AcousticChallenge(BaseModel):
    challenge: str = Field(desc="挑戰描述")
    severity: str = Field(desc="嚴重程度: mild/moderate/severe")
    physical_cause: str = Field(desc="物理原因")

class SceneUnderstanding(BaseModel):
    """場景理解 — 需要跨維度推理"""
    situation: str = Field(desc="場景敘述")
    acoustic_challenges: list[AcousticChallenge] = Field(desc="聲學挑戰列表")
    preservation_notes: list[str] = Field(desc="需要保留的環境聲線索")
    confidence: float = Field(desc="場景理解信心度 [0,1]")


# --- 第六層：策略型別 ---
class BeamformingParams(BaseModel):
    target_azimuth_deg: float = Field(desc="目標方位角（度）")
    beam_width_deg: float = Field(desc="波束寬度（度）")
    null_directions: list[float] = Field(desc="零點方向列表（度）")

class NoiseReductionParams(BaseModel):
    method: str = Field(desc="方法：spectral_subtraction/wiener/dnn_masking")
    aggressiveness: float = Field(desc="攻擊性 [0,1]")
    preserve_bands: list[str] = Field(desc="需保留的頻段描述")

class ProcessingStrategy(BaseModel):
    """處理策略 — 語義空間到物理空間的翻譯源"""
    beamforming: BeamformingParams
    noise_reduction: NoiseReductionParams
    gain_adjustment_db: float = Field(desc="整體增益調整 (dB)")
    compression_ratio: float = Field(desc="動態壓縮比")
    direct_to_processed_ratio: float = Field(desc="原始/處理後混合比 [0,1]")
    reasoning: str = Field(desc="策略決策推理過程")
    confidence: float = Field(desc="策略信心度 [0,1]")


# --- 第七層：意圖與偏好型別 ---
class UserIntent(BaseModel):
    primary_goal: str = Field(desc="主要目標")
    secondary_goals: list[str] = Field(desc="次要目標")
    constraints: list[str] = Field(desc="使用者約束")

class UserPreferences(BaseModel):
    noise_tolerance: str = Field(desc="噪音容忍度: low/medium/high")
    processing_preference: str = Field(desc="處理偏好: natural/balanced/maximal_clarity")
    environment_awareness: str = Field(desc="環境感知需求: minimal/moderate/full")
    known_situations: list[str] = Field(desc="已知場景的偏好策略")


# ═══════════════════════════════════════════════════════════════════════════
# 第一～三層：確定性 Primitive（純 Python 函式，不用 LLM）
# 這些是傳統 DSP ISA 的實現——GEPA 不優化它們
# ═══════════════════════════════════════════════════════════════════════════

def prim_sample_audio(duration_ms: float = 32.0, n_channels: int = 2,
                      sample_rate: int = 16000) -> RawSignal:
    """
    [PRIM] 第一層：物理感測
    BACKEND: deterministic (硬體)
    可靠性: 100%
    類比: CPU 的 LOAD 指令
    """
    n_samples = int(sample_rate * duration_ms / 1000)
    # 模擬菜市場音訊：多聲源混合
    t = np.linspace(0, duration_ms / 1000, n_samples)
    # 目標語音（攤販，正前方）
    target_speech = 0.3 * np.sin(2 * np.pi * 200 * t) * np.random.normal(1, 0.1, n_samples)
    # 背景多人交談（環繞）
    babble = 0.4 * np.random.randn(n_samples)
    # 偶發金屬碰撞（右側）
    impulse = np.zeros(n_samples)
    impulse[n_samples // 3] = 2.0  # 單一脈衝
    
    ch0 = (target_speech + babble + impulse * 0.3).tolist()  # 左耳
    ch1 = (target_speech * 0.8 + babble + impulse * 0.7).tolist()  # 右耳
    
    return RawSignal(
        samples=[ch0, ch1],
        sample_rate=sample_rate,
        n_channels=n_channels,
        duration_ms=duration_ms
    )


def prim_fft(signal: RawSignal) -> dict:
    """
    [PRIM] 第二層：FFT
    BACKEND: deterministic
    可靠性: 100%（數值精度內）
    """
    spectrum = np.fft.rfft(signal.samples[0])
    return {
        "magnitude": np.abs(spectrum).tolist(),
        "phase": np.angle(spectrum).tolist(),
        "freq_bins": len(spectrum)
    }


def prim_estimate_noise_psd(signal: RawSignal) -> list[float]:
    """
    [PRIM] 第二層：噪音功率譜密度估計
    BACKEND: deterministic (minimum statistics 方法)
    可靠性: 100%
    """
    spectrum = np.fft.rfft(signal.samples[0])
    # 簡化版 minimum statistics
    psd = np.abs(spectrum) ** 2
    noise_floor = np.percentile(psd, 25)  # 取 25th percentile 作為噪音底線
    return (psd * (psd < noise_floor * 4)).tolist()


def prim_beamform(signal: RawSignal, target_azimuth_deg: float = 0.0) -> list[float]:
    """
    [PRIM] 第二層：固定方向波束成形
    BACKEND: deterministic
    可靠性: 100%
    """
    ch0 = np.array(signal.samples[0])
    ch1 = np.array(signal.samples[1])
    # 簡化版 delay-and-sum beamformer
    delay_samples = int(0.01 * np.sin(np.radians(target_azimuth_deg)) * signal.sample_rate)
    if delay_samples > 0:
        ch1_delayed = np.roll(ch1, delay_samples)
    else:
        ch1_delayed = np.roll(ch1, delay_samples)
    beamformed = (ch0 + ch1_delayed) / 2.0
    return beamformed.tolist()


def comp_spectral_subtract(signal: RawSignal, noise_psd: list[float],
                           alpha: float = 1.0) -> list[float]:
    """
    [COMP] 第二層：頻譜減法
    = fft(signal) |> subtract_magnitude(noise, alpha) |> ifft()
    由三個 primitive 組合，仍完全確定性
    """
    spectrum = np.fft.rfft(signal.samples[0])
    noise = np.array(noise_psd[:len(spectrum)])
    magnitude = np.maximum(np.abs(spectrum) - alpha * np.sqrt(noise), 0)
    cleaned = magnitude * np.exp(1j * np.angle(spectrum))
    return np.fft.irfft(cleaned).tolist()


def prim_extract_mfcc(signal: RawSignal, n_coeffs: int = 13) -> str:
    """
    [PRIM] 第三層：MFCC 特徵提取
    BACKEND: deterministic
    返回文字摘要供 LLM 理解（因為 LLM 不直接理解張量）
    """
    # 簡化計算 — 真實系統用 librosa
    spectrum = np.abs(np.fft.rfft(signal.samples[0]))
    energy = np.sum(spectrum ** 2)
    spectral_centroid = np.sum(np.arange(len(spectrum)) * spectrum) / (np.sum(spectrum) + 1e-10)
    spectral_rolloff = np.searchsorted(np.cumsum(spectrum), 0.85 * np.sum(spectrum))
    
    return (f"Energy: {energy:.1f}, Spectral centroid: {spectral_centroid:.0f} bins, "
            f"Rolloff: {spectral_rolloff} bins, Distribution: "
            f"{'broadband' if spectral_centroid > len(spectrum) * 0.3 else 'low-frequency dominant'}")


def prim_estimate_snr(signal: RawSignal) -> float:
    """[PRIM] 第三層：信噪比估計 — deterministic"""
    s = np.array(signal.samples[0])
    signal_power = np.mean(s ** 2)
    # 簡化：用最低 10% 能量的幀作為噪音估計
    frame_size = len(s) // 10
    frames = [s[i:i+frame_size] for i in range(0, len(s) - frame_size, frame_size)]
    noise_power = min(np.mean(f ** 2) for f in frames) if frames else 1e-10
    return float(10 * np.log10(signal_power / (noise_power + 1e-10)))


def prim_estimate_rt60(signal: RawSignal) -> float:
    """[PRIM] 第三層：混響時間估計 — deterministic"""
    # 簡化版：從能量衰減曲線估計
    s = np.array(signal.samples[0])
    energy_curve = np.cumsum(s[::-1] ** 2)[::-1]
    energy_curve = energy_curve / (energy_curve[0] + 1e-10)
    # 找到能量降至 -60dB 的時間
    db_curve = 10 * np.log10(energy_curve + 1e-10)
    idx_60 = np.searchsorted(-db_curve, 60)
    return float(idx_60 / signal.sample_rate) if idx_60 < len(s) else 0.5


def comp_extract_full_features(signal: RawSignal) -> AcousticFeatures:
    """
    [COMP] 第三層：完整特徵提取
    由多個第三層 Primitive 組合
    仍然完全確定性
    """
    mfcc_summary = prim_extract_mfcc(signal)
    snr = prim_estimate_snr(signal)
    rt60 = prim_estimate_rt60(signal)
    
    s = np.array(signal.samples[0])
    energy = float(10 * np.log10(np.mean(s ** 2) + 1e-10) + 94)  # dB SPL
    spectrum = np.abs(np.fft.rfft(s))
    centroid = float(np.sum(np.arange(len(spectrum)) * spectrum) / (np.sum(spectrum) + 1e-10))
    centroid_hz = centroid * signal.sample_rate / (2 * len(spectrum))
    
    # 估計活躍聲源數（用頻譜峰值數量近似）
    peaks = np.diff(np.sign(np.diff(spectrum)))
    n_sources = int(np.sum(peaks < 0) / 5)  # 簡化估計
    
    # 時域模式判斷
    frame_energies = [np.mean(s[i:i+160]**2) for i in range(0, len(s)-160, 160)]
    energy_var = np.var(frame_energies) / (np.mean(frame_energies)**2 + 1e-10)
    if energy_var > 1.0:
        temporal = "impulsive"
    elif energy_var > 0.1:
        temporal = "modulated"
    else:
        temporal = "stationary"
    
    return AcousticFeatures(
        mfcc_summary=mfcc_summary,
        snr_db=round(snr, 1),
        rt60_s=round(rt60, 3),
        pitch_hz=round(centroid_hz, 1) if centroid_hz > 80 else None,
        n_active_sources=max(1, min(n_sources, 10)),
        spectral_centroid_hz=round(centroid_hz, 1),
        energy_db=round(energy, 1),
        temporal_pattern=temporal
    )


# ═══════════════════════════════════════════════════════════════════════════
# 第四層：感知描述層 — 進入語義空間
# ★ Shannon 切割的修復點 ★
# 這裡開始用 DSPy Signature + LLM
# ═══════════════════════════════════════════════════════════════════════════

# --- [PRIM] describe_noise: 從數值翻譯成感知語義 ---
class DescribeNoiseSig(dspy.Signature):
    """
    [PRIM] 第四層：噪音感知描述
    BACKEND: LLM
    RELIABILITY: source_identification_accuracy >= 0.80
    
    將聲學特徵翻譯成人類可理解的噪音描述。
    這是一個不可分解的語義原子操作——因為噪音的
    類型、方向、時間模式之間有強耦合。
    
    ★ 這個翻譯在傳統演算法中不可能 ——
      「多人交談聲，四周環繞」不是從 SNR 數字能精確計算出來的。
    """
    acoustic_features: str = dspy.InputField(
        desc="聲學特徵的文字描述，包含 SNR、頻譜特性、能量等"
    )
    user_context: str = dspy.InputField(
        desc="使用者上下文：年齡、聽力狀況、當前活動"
    )
    
    noise_sources_json: str = dspy.OutputField(
        desc="JSON 格式的噪音源列表，每個包含 type/direction/temporal/severity"
    )
    confidence: float = dspy.OutputField(
        desc="噪音描述的信心度 [0,1]"
    )


# --- [PRIM] describe_speech: 語音感知描述 ---
class DescribeSpeechSig(dspy.Signature):
    """
    [PRIM] 第四層：語音感知描述
    BACKEND: LLM
    RELIABILITY: n_speakers_accuracy >= 0.85 (for 1-4 speakers)
    FAILURE_MODE: >4 speakers -> n_speakers = -1 (meaning "many")
    """
    acoustic_features: str = dspy.InputField(
        desc="聲學特徵，特別關注基頻、調變模式、能量包絡"
    )
    
    n_speakers: int = dspy.OutputField(desc="估計說話者數量，>4 時返回 -1")
    target_direction: str = dspy.OutputField(desc="目標說話者方向描述")
    target_distance: str = dspy.OutputField(desc="估計距離: near/medium/far")
    intelligibility: str = dspy.OutputField(
        desc="可懂度: clear/slightly_masked/heavily_masked/inaudible"
    )
    confidence: float = dspy.OutputField(desc="信心度 [0,1]")


# --- [PRIM] describe_environment: 環境感知描述 ---
class DescribeEnvironmentSig(dspy.Signature):
    """
    [PRIM] 第四層：環境感知描述
    BACKEND: LLM
    RELIABILITY: environment_type_accuracy >= 0.75
    FAILURE_MODE: novel_environment -> confidence < 0.5
    """
    acoustic_features: str = dspy.InputField(
        desc="聲學特徵，關注混響、頻譜分布、時域模式"
    )
    
    environment_type: str = dspy.OutputField(desc="環境類型描述")
    acoustic_character: str = dspy.OutputField(desc="聲學特性描述")
    confidence: float = dspy.OutputField(desc="環境判斷信心度 [0,1]")


# ═══════════════════════════════════════════════════════════════════════════
# 第五層：場景理解層
# ═══════════════════════════════════════════════════════════════════════════

class ReasonAboutSceneSig(dspy.Signature):
    """
    [PRIM] 第五層：場景推理
    BACKEND: LLM (需要強推理能力 — 建議用大模型)
    RELIABILITY: situation_relevance >= 0.80
    
    ★ 這是一條 Primitive，因為「理解場景」不能被分解為更小的
      語義操作——它需要同時考慮所有感知維度並做跨維度推理。
    
    例如：「金屬碰撞聲可幫助李伯伯定位攤位」這個判斷
    需要同時理解噪音類型、使用者情境、和空間導航需求。
    """
    noise_description: str = dspy.InputField(desc="第四層噪音描述")
    speech_description: str = dspy.InputField(desc="第四層語音描述")
    environment_description: str = dspy.InputField(desc="第四層環境描述")
    user_profile: str = dspy.InputField(
        desc="使用者資料：年齡、聽損程度、偏好、當前活動"
    )
    recent_scene_history: str = dspy.InputField(
        desc="最近 N 個場景理解的摘要，用於連續性判斷"
    )
    
    situation: str = dspy.OutputField(desc="完整場景敘述")
    challenges_json: str = dspy.OutputField(
        desc="JSON: 聲學挑戰列表，每個含 challenge/severity/physical_cause"
    )
    preservation_notes_json: str = dspy.OutputField(
        desc="JSON: 需要保留的環境聲線索列表（附保留理由）"
    )
    confidence: float = dspy.OutputField(desc="場景理解信心度 [0,1]")


# ═══════════════════════════════════════════════════════════════════════════
# 第六層：策略生成層 — ★ 目前研究最大空缺 ★
# ═══════════════════════════════════════════════════════════════════════════

class GenerateBeamformingParamsSig(dspy.Signature):
    """
    [PRIM] 第六層：波束成形參數生成
    BACKEND: LLM + physics_constraints
    RELIABILITY: target_direction_error <= 15° in 90% of cases
    CONSTRAINT: beam_width >= 20°（物理約束：麥克風陣列最小波束寬度）
    
    ★ Primitive，因為波束參數需要同時考慮
      語義（目標說話者方向）和物理（陣列幾何約束）。
    """
    scene_understanding: str = dspy.InputField(desc="第五層場景理解")
    mic_geometry: str = dspy.InputField(
        desc="麥克風陣列幾何：間距、數量、排列方式"
    )
    
    target_azimuth_deg: float = dspy.OutputField(desc="目標方位角（度）[-180, 180]")
    beam_width_deg: float = dspy.OutputField(desc="波束寬度（度）[20, 360]")
    null_directions_json: str = dspy.OutputField(desc="JSON: 零點方向列表")
    reasoning: str = dspy.OutputField(desc="決策推理")


class GenerateNoiseReductionParamsSig(dspy.Signature):
    """
    [PRIM] 第六層：降噪參數生成
    BACKEND: LLM
    RELIABILITY: 策略應用後 PESQ 提升 >= 0.3 in 80% of cases
    
    ★ Primitive，因為降噪參數需要權衡使用者偏好和場景需求。
    """
    scene_understanding: str = dspy.InputField(desc="第五層場景理解")
    user_preferences: str = dspy.InputField(desc="使用者偏好：噪音容忍度、處理偏好等")
    
    method: str = dspy.OutputField(
        desc="降噪方法: spectral_subtraction/wiener/dnn_masking"
    )
    aggressiveness: float = dspy.OutputField(desc="攻擊性 [0, 1]")
    preserve_bands_json: str = dspy.OutputField(desc="JSON: 需保留頻段列表")
    reasoning: str = dspy.OutputField(desc="決策推理")


# --- 第六層唯一的確定性 Primitive ---
def prim_generate_gain_params(audiogram_json: str,
                               scene_understanding: str) -> dict:
    """
    [PRIM] 第六層：增益參數生成
    BACKEND: deterministic（NAL-NL2 聽力學公式）
    可靠性: 100%
    
    ★ 注意：這是語義邊界以上的確定性 Primitive。
      不是所有語義層操作都需要 LLM。
      增益計算有成熟的聽力學公式。
    """
    # NAL-NL2 簡化版
    # 真實實現會讀取 audiogram 的每個頻率點
    import json
    try:
        audiogram = json.loads(audiogram_json)
    except:
        audiogram = {"250": 30, "500": 35, "1000": 40, "2000": 50, "4000": 60}
    
    gain_db = {}
    for freq, hearing_loss in audiogram.items():
        # NAL-NL2 簡化公式：gain ≈ hearing_loss * 0.46 + adjustment
        gain_db[freq] = round(float(hearing_loss) * 0.46 + 5, 1)
    
    # 壓縮比根據聽損程度調整
    avg_loss = np.mean(list(audiogram.values()))
    compression = 1.0 + (avg_loss / 100) * 2  # 1:1 到 3:1
    
    return {
        "gain_per_frequency": gain_db,
        "compression_ratio": round(float(compression), 2),
        "attack_ms": 5.0,
        "release_ms": 50.0,
        "deterministic": True  # 標記這是確定性計算
    }


# ═══════════════════════════════════════════════════════════════════════════
# 第七層：意圖與偏好層
# ═══════════════════════════════════════════════════════════════════════════

class ParseIntentSig(dspy.Signature):
    """
    [PRIM] 第七層：意圖解析
    BACKEND: LLM
    RELIABILITY: primary_goal_extraction >= 0.90
    
    使用者可能不會每次都說話——可能只是按了一個按鈕。
    這時 intent 從歷史偏好和當前場景推斷。
    """
    user_action: str = dspy.InputField(
        desc="使用者動作：自然語言指令 或 'button_press:dissatisfied' 或 'none'"
    )
    current_scene: str = dspy.InputField(desc="當前場景理解摘要")
    user_history: str = dspy.InputField(desc="使用者歷史偏好和行為模式")
    
    primary_goal: str = dspy.OutputField(desc="推斷的主要目標")
    secondary_goals_json: str = dspy.OutputField(desc="JSON: 次要目標列表")
    constraints_json: str = dspy.OutputField(desc="JSON: 使用者約束列表")
    confidence: float = dspy.OutputField(desc="意圖解析信心度 [0,1]")


class UpdatePreferencesSig(dspy.Signature):
    """
    [PRIM] 第七層：偏好更新
    BACKEND: LLM
    RELIABILITY: preference_consistency >= 0.85
    
    ★ 從單次回饋推斷長期偏好變化是不可分解的語義推理。
      一個二元信號（滿意/不滿意）加上場景 context，
      要推斷偏好向量的哪個維度需要調整。
    """
    current_preferences: str = dspy.InputField(desc="當前偏好設定")
    user_feedback: str = dspy.InputField(
        desc="使用者回饋：button_press/verbal/implicit_behavior"
    )
    current_scene: str = dspy.InputField(desc="回饋發生時的場景")
    feedback_history: str = dspy.InputField(desc="最近 N 次回饋的摘要")
    
    updated_preferences_json: str = dspy.OutputField(desc="JSON: 更新後的偏好")
    change_reasoning: str = dspy.OutputField(desc="偏好變更的推理過程")
    drift_detected: bool = dspy.OutputField(
        desc="是否偵測到偏好漂移（如聽力退化導致的偏好變化）"
    )


# ═══════════════════════════════════════════════════════════════════════════
# COMPOSITE MODULES — 由 Primitive 組合而成的 DSPy Module
# ═══════════════════════════════════════════════════════════════════════════

class FullPerceptualDescription(dspy.Module):
    """
    [COMP] 第四層：完整感知描述
    = describe_noise + describe_speech + describe_environment
    confidence = min(三者)
    
    這是 Composite 因為三個子操作可以獨立測試和替換。
    """
    def __init__(self):
        super().__init__()
        # 三個 Primitive，各自獨立可優化
        self.describe_noise = dspy.ChainOfThought(DescribeNoiseSig)
        self.describe_speech = dspy.ChainOfThought(DescribeSpeechSig)
        self.describe_env = dspy.ChainOfThought(DescribeEnvironmentSig)
    
    def forward(self, acoustic_features: AcousticFeatures,
                user_context: str) -> dspy.Prediction:
        features_str = (
            f"SNR: {acoustic_features.snr_db} dB, "
            f"RT60: {acoustic_features.rt60_s} s, "
            f"Active sources: {acoustic_features.n_active_sources}, "
            f"Spectral centroid: {acoustic_features.spectral_centroid_hz} Hz, "
            f"Energy: {acoustic_features.energy_db} dB SPL, "
            f"Temporal pattern: {acoustic_features.temporal_pattern}, "
            f"MFCC: {acoustic_features.mfcc_summary}"
        )
        
        # 三個 Primitive 並行執行（Harness 的 Scheduler 可以並行化）
        noise_result = self.describe_noise(
            acoustic_features=features_str,
            user_context=user_context
        )
        speech_result = self.describe_speech(
            acoustic_features=features_str
        )
        env_result = self.describe_env(
            acoustic_features=features_str
        )
        
        # Composite 的組合邏輯：取最低信心度（保守策略）
        overall_confidence = min(
            float(noise_result.confidence),
            float(speech_result.confidence),
            float(env_result.confidence)
        )
        
        return dspy.Prediction(
            noise_description=noise_result.noise_sources_json,
            speech_description=(
                f"Speakers: {speech_result.n_speakers}, "
                f"Target: {speech_result.target_direction} at {speech_result.target_distance}, "
                f"Intelligibility: {speech_result.intelligibility}"
            ),
            environment_description=(
                f"Type: {env_result.environment_type}, "
                f"Character: {env_result.acoustic_character}"
            ),
            confidence=overall_confidence
        )


class SceneWithHistory(dspy.Module):
    """
    [COMP] 第五層：帶歷史的場景理解
    = reason_about_scene |> merge_with_history |> resolve_contradictions
    
    如果 30 秒前場景是「菜市場魚攤」，現在突然變成「安靜辦公室」，
    resolve_contradictions 會質疑新判斷。
    """
    def __init__(self):
        super().__init__()
        self.reason_scene = dspy.ChainOfThought(ReasonAboutSceneSig)
        # 矛盾解決也是一個 LLM Primitive
        self.resolve_contradictions = dspy.ChainOfThought(
            "current_scene, recent_history -> resolved_scene: str, "
            "is_scene_change: bool, resolution_reasoning: str"
        )
    
    def forward(self, percept: dspy.Prediction, user_profile: str,
                recent_scenes: list[str]) -> dspy.Prediction:
        history_str = " | ".join(recent_scenes[-5:]) if recent_scenes else "No history"
        
        scene_result = self.reason_scene(
            noise_description=percept.noise_description,
            speech_description=percept.speech_description,
            environment_description=percept.environment_description,
            user_profile=user_profile,
            recent_scene_history=history_str
        )
        
        # 如果有歷史，檢查矛盾
        if recent_scenes:
            resolved = self.resolve_contradictions(
                current_scene=scene_result.situation,
                recent_history=history_str
            )
            final_situation = resolved.resolved_scene
        else:
            final_situation = scene_result.situation
        
        return dspy.Prediction(
            situation=final_situation,
            challenges_json=scene_result.challenges_json,
            preservation_notes_json=scene_result.preservation_notes_json,
            confidence=float(scene_result.confidence)
        )


class GenerateFullStrategy(dspy.Module):
    """
    [COMP] 第六層：完整策略生成
    = generate_beamforming + generate_noise_reduction + generate_gain (deterministic)
    
    ★ 注意三個子模組的 BACKEND 不同：
      beamforming → LLM + physics
      noise_reduction → LLM
      gain → deterministic (NAL-NL2)
    """
    def __init__(self):
        super().__init__()
        self.gen_beam = dspy.ChainOfThought(GenerateBeamformingParamsSig)
        self.gen_nr = dspy.ChainOfThought(GenerateNoiseReductionParamsSig)
        # gain 不用 DSPy module — 它是確定性函式
        # ★ 這示範了 Composite 可以混合 LLM 和 deterministic 子操作
    
    def forward(self, scene: dspy.Prediction, user_prefs_str: str,
                audiogram_json: str) -> dspy.Prediction:
        scene_str = (
            f"Situation: {scene.situation}\n"
            f"Challenges: {scene.challenges_json}\n"
            f"Preservation notes: {scene.preservation_notes_json}"
        )
        
        # LLM Primitive: 波束成形
        beam_result = self.gen_beam(
            scene_understanding=scene_str,
            mic_geometry="BTE hearing aid, 2 mics, 10mm spacing, linear array"
        )
        
        # LLM Primitive: 降噪
        nr_result = self.gen_nr(
            scene_understanding=scene_str,
            user_preferences=user_prefs_str
        )
        
        # Deterministic Primitive: 增益（不經過 LLM）
        gain_result = prim_generate_gain_params(audiogram_json, scene_str)
        
        # 組合 — 合成策略推理
        combined_reasoning = (
            f"Beamforming: {beam_result.reasoning}\n"
            f"Noise reduction: {nr_result.reasoning}\n"
            f"Gain: deterministic NAL-NL2, compression={gain_result['compression_ratio']}"
        )
        
        return dspy.Prediction(
            target_azimuth_deg=float(beam_result.target_azimuth_deg),
            beam_width_deg=float(beam_result.beam_width_deg),
            null_directions_json=beam_result.null_directions_json,
            nr_method=nr_result.method,
            nr_aggressiveness=float(nr_result.aggressiveness),
            preserve_bands_json=nr_result.preserve_bands_json,
            gain_per_frequency=gain_result["gain_per_frequency"],
            compression_ratio=gain_result["compression_ratio"],
            combined_reasoning=combined_reasoning,
            confidence=min(0.9, float(beam_result.target_azimuth_deg != 0))
        )


# ═══════════════════════════════════════════════════════════════════════════
# 語意-物理翻譯器 (Semantic → Physical Translator)
# ★ 整個 IR 中最獨特的 Composite：輸入在語義空間，輸出在物理空間
# BACKEND: deterministic — 一旦策略確定，DSP 參數就確定
# ═══════════════════════════════════════════════════════════════════════════

def comp_strategy_to_dsp_params(strategy: dspy.Prediction,
                                 mic_spacing_m: float = 0.01,
                                 sample_rate: int = 16000) -> DSPParameterSet:
    """
    [COMP] 第六→二層：語意到物理的下行翻譯
    BACKEND: deterministic
    
    ★ 輸入是語義空間的（ProcessingStrategy with 自然語言推理）
    ★ 輸出是物理空間的（精確的濾波器係數和波束權重）
    ★ 翻譯本身是確定性的——LLM 的作用在於生成策略，
      翻譯過程是純數學
    """
    import json
    
    # 1. 波束成形權重計算（確定性）
    azimuth_rad = np.radians(strategy.target_azimuth_deg)
    d = mic_spacing_m
    c = 343.0  # 聲速 m/s
    freq_center = 2000  # 2kHz 中心頻率
    phase_diff = 2 * np.pi * freq_center * d * np.sin(azimuth_rad) / c
    beam_weights = [1.0, float(np.cos(phase_diff))]
    
    # 2. 降噪遮罩計算（確定性）
    n_bins = 129  # 256-point FFT
    try:
        preserve = json.loads(strategy.preserve_bands_json)
    except:
        preserve = []
    
    mask = np.ones(n_bins) * strategy.nr_aggressiveness
    # 保留頻段的遮罩設為較低值
    for band in preserve:
        if isinstance(band, str) and "low" in band.lower():
            mask[:n_bins // 4] *= 0.3
        elif isinstance(band, str) and "mid" in band.lower():
            mask[n_bins // 4: n_bins * 3 // 4] *= 0.3
    
    # 3. 增益濾波器係數（確定性，從 gain_per_frequency 計算 FIR）
    gain_dict = strategy.gain_per_frequency
    if isinstance(gain_dict, dict):
        gains = list(gain_dict.values())
    else:
        gains = [20.0] * 6
    
    # 簡化版：從頻域增益生成 FIR 係數
    freq_response = np.interp(
        np.linspace(0, 8000, n_bins),
        [250, 500, 1000, 2000, 4000, 8000][:len(gains)],
        [10 ** (g / 20) for g in gains[:6]]
    )
    filter_coeffs = np.fft.irfft(freq_response, n=32).tolist()
    
    return DSPParameterSet(
        filter_coeffs=filter_coeffs,
        beam_weights=beam_weights,
        noise_mask=mask.tolist(),
        compression_ratio=strategy.compression_ratio,
        attack_ms=5.0,
        release_ms=50.0
    )


# ═══════════════════════════════════════════════════════════════════════════
# HARNESS — 橫跨 Runtime + Linker + Scheduler + Persistent Store
# 這是整個系統的「操作系統」
# ═══════════════════════════════════════════════════════════════════════════

class AcousticSemanticHarness(dspy.Module):
    """
    ★★★ 最頂層 Composite：完整的七層管線 ★★★
    
    [COMP] intent_aware_strategy
    = 第一層(sample) → 第二層(DSP) → 第三層(features)
      → 第四層(percept) → 第五層(scene) → 第六層(strategy)
      → 翻譯回第二層(DSP params)
    
    Harness 的四個子系統：
    
    1. Semantic Linker — 各層輸出→輸入的格式適配
       （在 forward() 中以字串序列化實現）
    
    2. Semantic Runtime — Context window 管理、Error recovery
       （在 forward() 的 try/except 和 fallback 邏輯中實現）
    
    3. Semantic Scheduler — 模型選擇、延遲約束
       （在 __init__ 中通過 dspy.context 配置不同層用不同模型）
    
    4. Persistent Store — 偏好持久化、場景歷史
       （在 __init__ 中初始化，跨 forward() 呼叫保持狀態）
    """
    
    def __init__(self,
                 fast_lm=None,    # 第四層用的小模型（低延遲）
                 strong_lm=None,  # 第五、六層用的大模型（強推理）
                 ):
        super().__init__()
        
        # === Semantic Scheduler: 不同層用不同模型 ===
        self.fast_lm = fast_lm    # e.g. gpt-4o-mini, Qwen-7B
        self.strong_lm = strong_lm  # e.g. gpt-4o, Claude Sonnet
        
        # === Semantic Modules（全部是 GEPA 可優化的） ===
        # 第四層 Composite
        self.perceptual_desc = FullPerceptualDescription()
        # 第五層 Composite
        self.scene_understanding = SceneWithHistory()
        # 第六層 Composite
        self.strategy_gen = GenerateFullStrategy()
        # 第七層 Primitives
        self.parse_intent = dspy.ChainOfThought(ParseIntentSig)
        self.update_prefs = dspy.ChainOfThought(UpdatePreferencesSig)
        
        # === Persistent Store ===
        self.scene_history: list[str] = []       # 場景歷史
        self.feedback_history: list[str] = []    # 回饋歷史
        self.current_preferences = {
            "noise_tolerance": "medium",
            "processing_preference": "natural",
            "environment_awareness": "moderate",
            "known_situations": ["菜市場: 增強正前方, 保留環境感"]
        }
        self.current_dsp_params: Optional[DSPParameterSet] = None
    
    def forward(self,
                # --- 輸入 ---
                raw_signal: Optional[RawSignal] = None,
                user_action: str = "none",
                audiogram_json: str = '{"250":30,"500":35,"1000":40,"2000":50,"4000":60}',
                user_profile: str = "72歲男性，雙耳中度感音神經性聽損，偏好自然聲",
                ) -> dspy.Prediction:
        """
        ★ 控制迴路的一次完整執行 ★
        
        多速率執行模式：
        - 快速通道（每幀 <10ms）：第一→二層，用 cached DSP params
        - 慢速通道（每 500ms-2s）：第三→五層，更新場景
        - 極慢通道（使用者觸發）：第六→七層，更新策略
        
        這裡展示的是完整通道（全部七層都執行）。
        真實系統中，Scheduler 會根據延遲預算決定跑哪些層。
        """
        
        import json
        
        # ═══ 第一層：物理感測（確定性）═══
        if raw_signal is None:
            raw_signal = prim_sample_audio(duration_ms=32.0)
        
        # ═══ 第二層：快速通道 DSP（確定性，用 cached 參數）═══
        if self.current_dsp_params is not None:
            # 用上一次的參數做即時處理（<10ms）
            processed = prim_beamform(raw_signal,
                                      self.current_dsp_params.beam_weights[0] * 30)
        else:
            processed = raw_signal.samples[0]
        
        # ═══ 第三層：特徵提取（確定性）═══
        features = comp_extract_full_features(raw_signal)
        
        # ═══ 第四層：感知描述（LLM — 用小模型）═══
        # Semantic Scheduler: 第四層用 fast_lm
        context_mgr = dspy.context(lm=self.fast_lm) if self.fast_lm else nullcontext()
        try:
            with context_mgr:
                percept = self.perceptual_desc(
                    acoustic_features=features,
                    user_context=user_profile
                )
        except Exception as e:
            # Semantic Runtime: Error recovery — LLM 幻覺或超時時的 fallback
            percept = dspy.Prediction(
                noise_description='[{"type":"unknown","direction":"unknown","temporal":"unknown","severity":"moderate"}]',
                speech_description="Speakers: 1, Target: front, Intelligibility: unknown",
                environment_description="Type: unknown, Character: noisy",
                confidence=0.3
            )
        
        # ═══ 第五層：場景理解（LLM — 用大模型）═══
        # Semantic Scheduler: 第五層用 strong_lm
        context_mgr = dspy.context(lm=self.strong_lm) if self.strong_lm else nullcontext()
        try:
            with context_mgr:
                scene = self.scene_understanding(
                    percept=percept,
                    user_profile=user_profile,
                    recent_scenes=self.scene_history
                )
        except Exception as e:
            scene = dspy.Prediction(
                situation="Unable to determine scene",
                challenges_json='[]',
                preservation_notes_json='[]',
                confidence=0.2
            )
        
        # Persistent Store: 記錄場景歷史
        self.scene_history.append(scene.situation)
        if len(self.scene_history) > 20:
            self.scene_history = self.scene_history[-20:]
        
        # ═══ 第七層：意圖解析（如果有使用者動作）═══
        if user_action != "none":
            intent = self.parse_intent(
                user_action=user_action,
                current_scene=scene.situation,
                user_history=json.dumps(self.current_preferences, ensure_ascii=False)
            )
            
            # 如果是回饋，更新偏好
            if "dissatisfied" in user_action or "satisfied" in user_action:
                pref_update = self.update_prefs(
                    current_preferences=json.dumps(self.current_preferences,
                                                    ensure_ascii=False),
                    user_feedback=user_action,
                    current_scene=scene.situation,
                    feedback_history=" | ".join(self.feedback_history[-5:])
                )
                self.feedback_history.append(
                    f"{user_action} in {scene.situation[:50]}"
                )
                # 持久化更新後的偏好
                try:
                    updated = json.loads(pref_update.updated_preferences_json)
                    self.current_preferences.update(updated)
                except:
                    pass
        
        # ═══ 第六層：策略生成（LLM + deterministic 混合）═══
        prefs_str = json.dumps(self.current_preferences, ensure_ascii=False)
        
        try:
            with context_mgr:  # 用 strong_lm
                strategy = self.strategy_gen(
                    scene=scene,
                    user_prefs_str=prefs_str,
                    audiogram_json=audiogram_json
                )
        except Exception as e:
            # Fallback 策略
            strategy = dspy.Prediction(
                target_azimuth_deg=0.0,
                beam_width_deg=60.0,
                null_directions_json='[]',
                nr_method="wiener",
                nr_aggressiveness=0.5,
                preserve_bands_json='["low-frequency environmental"]',
                gain_per_frequency={"250":15,"500":17,"1000":20,"2000":25,"4000":30},
                compression_ratio=1.5,
                combined_reasoning="Fallback strategy due to error",
                confidence=0.3
            )
        
        # ═══ 語意→物理翻譯（確定性）═══
        dsp_params = comp_strategy_to_dsp_params(strategy)
        
        # Persistent Store: 快取 DSP 參數供快速通道使用
        self.current_dsp_params = dsp_params
        
        return dspy.Prediction(
            # 暴露所有中間層的結果 — IR 的可觀測性
            features=features,
            percept=percept,
            scene=scene,
            strategy=strategy,
            dsp_params=dsp_params,
            scene_history=self.scene_history[-5:],
            current_preferences=self.current_preferences
        )


# ═══════════════════════════════════════════════════════════════════════════
# GEPA 優化 — 用 GEPA 編譯整個管線
# ★ GEPA 的 feedback function 是整個系統的「可靠性規格」
# ═══════════════════════════════════════════════════════════════════════════

def create_acoustic_feedback_metric(gold, pred, trace=None,
                                     pred_name=None, pred_trace=None):
    """
    GEPA 的 feedback metric — 這是整個系統的「可靠性契約」
    
    GEPA 的核心洞察：它不只看分數，還看文字回饋。
    我們把領域知識編碼在回饋函式中——
    物理約束、聽力學原則、使用者體驗準則。
    
    ★ 這個函式對應 Semantic IR 中每個 Primitive 的
      RELIABILITY 和 CONSTRAINT 規格
    """
    import json
    score = 0.0
    feedback_parts = []
    
    # --- 第四層 Primitive 的可靠性檢查 ---
    if pred_name and "describe_noise" in pred_name:
        try:
            sources = json.loads(pred.noise_sources_json)
            if len(sources) > 0:
                score += 0.5
                # 物理一致性檢查
                if hasattr(gold, 'snr_db') and gold.snr_db > 20:
                    if any(s.get('severity') == 'severe' for s in sources):
                        feedback_parts.append(
                            "PHYSICS VIOLATION: SNR > 20dB but noise rated severe. "
                            "High SNR means noise is low relative to signal."
                        )
                        score -= 0.3
                    else:
                        score += 0.3
                        feedback_parts.append("Noise severity consistent with SNR.")
            else:
                feedback_parts.append("No noise sources identified — try to identify at least one.")
        except:
            feedback_parts.append("Failed to parse noise_sources_json as valid JSON.")
        
        return dspy.Prediction(
            score=score,
            feedback="\n".join(feedback_parts) if feedback_parts else f"Score: {score}"
        )
    
    # --- 第五層 Primitive 的可靠性檢查 ---
    if pred_name and "reason_scene" in pred_name:
        if hasattr(pred, 'situation') and len(pred.situation) > 20:
            score += 0.4
        if hasattr(pred, 'challenges_json'):
            try:
                challenges = json.loads(pred.challenges_json)
                if len(challenges) > 0:
                    score += 0.3
                    # 物理因果鏈檢查
                    for c in challenges:
                        if 'physical_cause' in c and len(c['physical_cause']) > 10:
                            score += 0.1
                        else:
                            feedback_parts.append(
                                f"Challenge '{c.get('challenge','')}' lacks physical cause. "
                                "Every acoustic challenge must trace to a physical mechanism."
                            )
            except:
                feedback_parts.append("challenges_json parse failed.")
        if hasattr(pred, 'preservation_notes_json'):
            try:
                notes = json.loads(pred.preservation_notes_json)
                if len(notes) > 0:
                    score += 0.2
                    feedback_parts.append("Good: preservation notes present.")
                else:
                    feedback_parts.append(
                        "No preservation notes. Think: which sounds help the user "
                        "navigate or stay aware of their environment?"
                    )
            except:
                pass
        
        return dspy.Prediction(
            score=min(score, 1.0),
            feedback="\n".join(feedback_parts) if feedback_parts else f"Score: {score}"
        )
    
    # --- 第六層 Primitive 的可靠性 + 物理約束檢查 ---
    if pred_name and "gen_beam" in pred_name:
        if hasattr(pred, 'target_azimuth_deg'):
            az = float(pred.target_azimuth_deg)
            bw = float(pred.beam_width_deg) if hasattr(pred, 'beam_width_deg') else 60
            
            if -180 <= az <= 180:
                score += 0.3
            else:
                feedback_parts.append(
                    f"PHYSICS CONSTRAINT: azimuth {az}° out of range [-180, 180]."
                )
            
            # ★ 物理約束：BTE 助聽器最小波束寬度
            if bw >= 20:
                score += 0.3
                feedback_parts.append("Beam width respects physical minimum.")
            else:
                feedback_parts.append(
                    f"PHYSICS VIOLATION: beam_width {bw}° < 20°. "
                    "A 2-mic BTE array with 10mm spacing cannot form beams "
                    "narrower than ~20° at speech frequencies."
                )
            
            if hasattr(pred, 'reasoning') and len(pred.reasoning) > 30:
                score += 0.4
                feedback_parts.append("Good reasoning provided.")
            else:
                feedback_parts.append(
                    "Provide detailed reasoning: why this direction? "
                    "What acoustic evidence supports this choice?"
                )
        
        return dspy.Prediction(
            score=min(score, 1.0),
            feedback="\n".join(feedback_parts) if feedback_parts else f"Score: {score}"
        )
    
    if pred_name and "gen_nr" in pred_name:
        if hasattr(pred, 'aggressiveness'):
            agg = float(pred.aggressiveness)
            if 0 <= agg <= 1:
                score += 0.3
            else:
                feedback_parts.append(
                    f"Aggressiveness {agg} out of range [0,1]."
                )
            
            # 使用者偏好一致性檢查
            if hasattr(gold, 'user_prefs_natural') and gold.user_prefs_natural:
                if agg > 0.8:
                    feedback_parts.append(
                        "User prefers 'natural' sound but aggressiveness > 0.8. "
                        "Natural preference typically maps to aggressiveness 0.3-0.5."
                    )
                    score -= 0.2
            
            if hasattr(pred, 'preserve_bands_json'):
                try:
                    bands = json.loads(pred.preserve_bands_json)
                    if len(bands) > 0:
                        score += 0.3
                        feedback_parts.append(
                            "Good: preserve_bands specified for environmental awareness."
                        )
                except:
                    pass
            
            if hasattr(pred, 'reasoning') and len(pred.reasoning) > 30:
                score += 0.4
        
        return dspy.Prediction(
            score=min(score, 1.0),
            feedback="\n".join(feedback_parts) if feedback_parts else f"Score: {score}"
        )
    
    # --- 全管線整體評估 ---
    if hasattr(pred, 'dsp_params') and pred.dsp_params is not None:
        score += 0.3
    if hasattr(pred, 'scene') and hasattr(pred.scene, 'confidence'):
        if pred.scene.confidence > 0.5:
            score += 0.3
    if hasattr(pred, 'strategy') and hasattr(pred.strategy, 'combined_reasoning'):
        if len(str(pred.strategy.combined_reasoning)) > 50:
            score += 0.4
    
    return dspy.Prediction(
        score=min(score, 1.0),
        feedback="\n".join(feedback_parts) if feedback_parts
                 else f"Overall pipeline score: {score}"
    )


def create_training_examples():
    """
    創建訓練集——李伯伯一天中的不同場景
    每個 Example 代表一個（輸入, 期望行為）對
    """
    examples = []
    
    # 場景 1: 菜市場魚攤（核心場景）
    examples.append(dspy.Example(
        scenario="market_fish_stall",
        snr_db=5.0,
        rt60_s=0.8,
        n_active_sources=6,
        energy_db=78.0,
        temporal_pattern="modulated",
        user_profile="72歲男性，雙耳中度感音神經性聽損，偏好自然聲",
        user_action="none",
        # 期望行為
        expected_env="indoor market",
        expected_target_dir="front",
        expected_nr_agg_range=(0.3, 0.6),  # natural preference
        expected_beam_width_range=(30, 60),
        user_prefs_natural=True,
    ).with_inputs(
        "scenario", "snr_db", "rt60_s", "n_active_sources",
        "energy_db", "temporal_pattern", "user_profile", "user_action"
    ))
    
    # 場景 2: 安靜的家中跟老伴說話
    examples.append(dspy.Example(
        scenario="home_quiet",
        snr_db=25.0,
        rt60_s=0.4,
        n_active_sources=1,
        energy_db=55.0,
        temporal_pattern="modulated",
        user_profile="72歲男性，雙耳中度感音神經性聽損，偏好自然聲",
        user_action="none",
        expected_env="home/living room",
        expected_target_dir="front",
        expected_nr_agg_range=(0.0, 0.2),
        expected_beam_width_range=(60, 120),
        user_prefs_natural=True,
    ).with_inputs(
        "scenario", "snr_db", "rt60_s", "n_active_sources",
        "energy_db", "temporal_pattern", "user_profile", "user_action"
    ))
    
    # 場景 3: 看電視 + 老伴說話
    examples.append(dspy.Example(
        scenario="tv_plus_conversation",
        snr_db=10.0,
        rt60_s=0.5,
        n_active_sources=3,
        energy_db=65.0,
        temporal_pattern="modulated",
        user_profile="72歲男性，雙耳中度感音神經性聽損，偏好自然聲",
        user_action="none",
        expected_env="home/living room",
        expected_target_dir="variable",
        expected_nr_agg_range=(0.2, 0.5),
        expected_beam_width_range=(40, 80),
        user_prefs_natural=True,
    ).with_inputs(
        "scenario", "snr_db", "rt60_s", "n_active_sources",
        "energy_db", "temporal_pattern", "user_profile", "user_action"
    ))
    
    # 場景 4: 公園散步（風聲 + 兒童笑聲）
    examples.append(dspy.Example(
        scenario="park_walking",
        snr_db=15.0,
        rt60_s=0.1,  # 戶外幾乎無混響
        n_active_sources=4,
        energy_db=60.0,
        temporal_pattern="stationary",
        user_profile="72歲男性，雙耳中度感音神經性聽損，偏好自然聲",
        user_action="none",
        expected_env="outdoor park",
        expected_target_dir="variable",
        expected_nr_agg_range=(0.1, 0.4),
        expected_beam_width_range=(60, 180),
        user_prefs_natural=True,
    ).with_inputs(
        "scenario", "snr_db", "rt60_s", "n_active_sources",
        "energy_db", "temporal_pattern", "user_profile", "user_action"
    ))
    
    # 場景 5: 菜市場 + 使用者按「不滿意」按鈕
    examples.append(dspy.Example(
        scenario="market_dissatisfied",
        snr_db=3.0,
        rt60_s=0.9,
        n_active_sources=8,
        energy_db=82.0,
        temporal_pattern="modulated",
        user_profile="72歲男性，雙耳中度感音神經性聽損，偏好自然聲",
        user_action="button_press:dissatisfied",
        expected_env="indoor market",
        expected_target_dir="front",
        expected_nr_agg_range=(0.5, 0.8),  # 按了不滿意，應該增強降噪
        expected_beam_width_range=(20, 40),  # 按了不滿意，應該收窄波束
        user_prefs_natural=True,
    ).with_inputs(
        "scenario", "snr_db", "rt60_s", "n_active_sources",
        "energy_db", "temporal_pattern", "user_profile", "user_action"
    ))
    
    return examples


def compile_with_gepa():
    """
    ★★★ 用 GEPA 編譯整個管線 ★★★
    
    GEPA 做的事情類比 LLVM 的 optimization passes：
    1. 它看到每個 Primitive 的失敗案例
    2. 用 reflection_lm 分析失敗原因
    3. 提出改進的 prompt（= 改進的指令）
    4. 在 Pareto frontier 上保留最佳候選
    
    GEPA 的 feedback function 就是 IR 的可靠性規格。
    物理約束以文字回饋的形式注入 GEPA 的反思過程。
    """
    # 配置
    task_lm = dspy.LM("openai/gpt-4o-mini", temperature=0.7)
    reflection_lm = dspy.LM("openai/gpt-4o", temperature=1.0, max_tokens=16000)
    dspy.configure(lm=task_lm)
    
    # 創建 Harness
    harness = AcousticSemanticHarness(
        fast_lm=dspy.LM("openai/gpt-4o-mini"),    # 第四層
        strong_lm=dspy.LM("openai/gpt-4o")         # 第五、六層
    )
    
    # 訓練集
    examples = create_training_examples()
    train_set = examples[:3]
    val_set = examples[3:]
    
    # ★ GEPA 編譯
    optimizer = dspy.GEPA(
        metric=create_acoustic_feedback_metric,
        auto="medium",
        num_threads=4,
        track_stats=True,
        reflection_lm=reflection_lm,
        # GEPA 特有：指定每個 predictor 的回饋粒度
        reflection_minibatch_size=3,
    )
    
    optimized_harness = optimizer.compile(
        harness,
        trainset=train_set,
        valset=val_set,
    )
    
    return optimized_harness


# ═══════════════════════════════════════════════════════════════════════════
# 完整架構圖的文字版
# ═══════════════════════════════════════════════════════════════════════════

ARCHITECTURE_MAP = """
╔═══════════════════════════════════════════════════════════════════════════╗
║                    ACOUSTIC SEMANTIC IR (ASIR) v0.1                     ║
║              DSPy + GEPA Implementation Architecture                    ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                                                                         ║
║  Layer 7: Intent & Preference                                          ║
║  ┌──────────────────────────────────────────────────────────────────┐  ║
║  │ [PRIM] ParseIntentSig         → dspy.ChainOfThought  → LLM     │  ║
║  │ [PRIM] UpdatePreferencesSig   → dspy.ChainOfThought  → LLM     │  ║
║  │                                                                  │  ║
║  │ 李伯伯按了「不滿意」→ 推斷「太吵」→ 更新 noise_tolerance       │  ║
║  └──────────────────────────────┬───────────────────────────────────┘  ║
║                                 │                                       ║
║  Layer 6: Strategy Generation   │ ★ 最大研究空缺                       ║
║  ┌──────────────────────────────┴───────────────────────────────────┐  ║
║  │ [PRIM] GenerateBeamformingSig → dspy.ChainOfThought → LLM+phys │  ║
║  │ [PRIM] GenerateNRSig         → dspy.ChainOfThought → LLM      │  ║
║  │ [PRIM] prim_generate_gain()  → pure Python function → determ.  │  ║
║  │ [COMP] GenerateFullStrategy  → dspy.Module (mixes all above)   │  ║
║  │                                                                  │  ║
║  │ ★ comp_strategy_to_dsp_params(): 語意→物理翻譯 (deterministic)  │  ║
║  └──────────┬────────────────────────────────────────────┬──────────┘  ║
║             │                                            │              ║
║  ═══════════╪══ SEMANTIC BOUNDARY (Shannon Cut) ═════════╪══════════   ║
║             │                                            │              ║
║  Layer 5: Scene Understanding   ↑ 回饋路徑               │              ║
║  ┌──────────┴───────────────────┐                        │              ║
║  │ [PRIM] ReasonAboutSceneSig  │                        │              ║
║  │   → dspy.ChainOfThought     │  策略→場景：           │              ║
║  │   → strong_lm (大模型)      │  若策略執行後效果差    │              ║
║  │ [COMP] SceneWithHistory     │  → 場景判斷可能有誤    │              ║
║  │   → 包含矛盾解決           │  → 需要重新推理        │              ║
║  └──────────┬──────────────────┘                        │              ║
║             │                                            │              ║
║  Layer 4: Perceptual Description                        │              ║
║  ┌──────────┴──────────────────────────────────────┐    │              ║
║  │ [PRIM] DescribeNoiseSig    → fast_lm (小模型)  │    │              ║
║  │ [PRIM] DescribeSpeechSig   → fast_lm           │    │              ║
║  │ [PRIM] DescribeEnvSig      → fast_lm           │    │              ║
║  │ [COMP] FullPerceptualDescription (parallelize)  │    │              ║
║  └──────────┬──────────────────────────────────────┘    │              ║
║             │                                            │              ║
║  ═══════════╪══ SEMANTIC BOUNDARY ═══════════════════════╪══════════   ║
║             │                                            │              ║
║  Layer 3: Acoustic Features (deterministic)             │              ║
║  ┌──────────┴──────────────────────────────────────┐    │              ║
║  │ [PRIM] prim_extract_mfcc()                      │    │              ║
║  │ [PRIM] prim_estimate_snr()                      │    │              ║
║  │ [PRIM] prim_estimate_rt60()                     │    │              ║
║  │ [COMP] comp_extract_full_features()             │    │              ║
║  └──────────┬──────────────────────────────────────┘    │              ║
║             │                                            │              ║
║  Layer 2: Signal Processing (deterministic)             │              ║
║  ┌──────────┴──────────────────────────────────────┐    │              ║
║  │ [PRIM] prim_fft()                               │    │              ║
║  │ [PRIM] prim_estimate_noise_psd()                │    │              ║
║  │ [PRIM] prim_beamform()  ←── DSPParameterSet ────┘    │              ║
║  │ [COMP] comp_spectral_subtract()                 │ ◄──┘              ║
║  └──────────┬──────────────────────────────────────┘                   ║
║             │                                                           ║
║  Layer 1: Physical Sensing (deterministic, hardware)                   ║
║  ┌──────────┴──────────────────────────────────────┐                   ║
║  │ [PRIM] prim_sample_audio()                      │                   ║
║  └─────────────────────────────────────────────────┘                   ║
║                                                                         ║
╠═══════════════════════════════════════════════════════════════════════════╣
║  HARNESS = AcousticSemanticHarness(dspy.Module)                        ║
║  ├─ Semantic Linker:    forward() 中的字串序列化和格式適配              ║
║  ├─ Semantic Runtime:   try/except fallback + dspy.context             ║
║  ├─ Semantic Scheduler: fast_lm (L4) vs strong_lm (L5-6)             ║
║  └─ Persistent Store:   scene_history, feedback_history, preferences   ║
║                                                                         ║
║  GEPA Optimizer:                                                        ║
║  ├─ Feedback metric:   create_acoustic_feedback_metric()               ║
║  │   └─ Encodes:  物理約束 + 聽力學原則 + 使用者體驗準則              ║
║  ├─ Per-predictor feedback:  每個 PRIM 有獨立的回饋邏輯              ║
║  └─ Reflection:  用 strong_lm 反思失敗案例，自動改進 prompt           ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""


# ═══════════════════════════════════════════════════════════════════════════
# 提供 nullcontext for Python < 3.10 compatibility
# ═══════════════════════════════════════════════════════════════════════════
from contextlib import nullcontext


# ═══════════════════════════════════════════════════════════════════════════
# 示範執行（不需要 API key — 只展示確定性層）
# ═══════════════════════════════════════════════════════════════════════════

def demo_deterministic_layers():
    """
    展示前三層（確定性）的完整執行——不需要 LLM API
    這些層的輸出就是第四層 LLM Primitive 的輸入
    """
    print("=" * 70)
    print("DEMO: 確定性層（第一～三層）完整執行")
    print("場景：李伯伯，12:15，菜市場魚攤")
    print("=" * 70)
    
    # 第一層
    print("\n[Layer 1] Physical Sensing — prim_sample_audio()")
    signal = prim_sample_audio(duration_ms=32.0, n_channels=2)
    print(f"  Channels: {signal.n_channels}")
    print(f"  Sample rate: {signal.sample_rate} Hz")
    print(f"  Duration: {signal.duration_ms} ms")
    print(f"  Samples per channel: {len(signal.samples[0])}")
    
    # 第二層
    print("\n[Layer 2] Signal Processing")
    spectrum = prim_fft(signal)
    print(f"  [PRIM] FFT: {spectrum['freq_bins']} frequency bins")
    
    noise_psd = prim_estimate_noise_psd(signal)
    print(f"  [PRIM] Noise PSD: estimated {sum(1 for x in noise_psd if x > 0)} active bins")
    
    beamformed = prim_beamform(signal, target_azimuth_deg=0.0)
    print(f"  [PRIM] Beamform(0°): {len(beamformed)} samples")
    
    cleaned = comp_spectral_subtract(signal, noise_psd, alpha=1.0)
    print(f"  [COMP] Spectral subtract: {len(cleaned)} samples")
    
    # 第三層
    print("\n[Layer 3] Acoustic Features")
    features = comp_extract_full_features(signal)
    print(f"  [COMP] Full features extracted:")
    print(f"    SNR: {features.snr_db} dB")
    print(f"    RT60: {features.rt60_s} s")
    print(f"    Active sources: {features.n_active_sources}")
    print(f"    Spectral centroid: {features.spectral_centroid_hz} Hz")
    print(f"    Energy: {features.energy_db} dB SPL")
    print(f"    Temporal pattern: {features.temporal_pattern}")
    print(f"    MFCC summary: {features.mfcc_summary}")
    
    # 第六層確定性 Primitive
    print("\n[Layer 6] Deterministic Primitive — prim_generate_gain_params()")
    audiogram = '{"250":30,"500":35,"1000":40,"2000":50,"4000":60}'
    gain = prim_generate_gain_params(audiogram, "market scene")
    print(f"  Gain per frequency: {gain['gain_per_frequency']}")
    print(f"  Compression ratio: {gain['compression_ratio']}")
    print(f"  Deterministic: {gain['deterministic']}")
    
    print("\n" + "=" * 70)
    print("以上是不需要 LLM 的部分。")
    print("第四～七層需要 LLM API (dspy.configure(lm=...) 後執行)")
    print("GEPA 優化需要呼叫 compile_with_gepa()")
    print("=" * 70)
    
    return features


if __name__ == "__main__":
    demo_deterministic_layers()
    print("\n" + ARCHITECTURE_MAP)
