import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# 페이지 구성 설정
st.set_page_config(
    page_title="선박 저항 계산 대시보드",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 해수 물성치 상수
RHO_SEAWATER = 1025.0    # 해수 밀도 (kg/m^3)
GRAVITY = 9.80665        # 중력 가속도 (m/s^2)
NU_SEAWATER = 1.139e-6    # 15°C 기준 해수 동점성계수 (m^2/s)

# 프리미엄 디자인 및 스타일링을 위한 커스텀 CSS 적용
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Noto+Sans+KR:wght@300;400;500;700&display=swap');
    
    /* 폰트 전역 적용 */
    html, body, [class*="css"], .stApp {
        font-family: 'Outfit', 'Noto Sans KR', sans-serif;
    }
    
    /* 제목 스타일링 */
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #1D3557, #457B9D);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .subtitle {
        font-size: 1.1rem;
        color: #6c757d;
        margin-bottom: 2rem;
    }
    
    /* 유리 질감의 카드 컴포넌트 */
    .card {
        background: rgba(255, 255, 255, 0.95);
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.04);
        margin-bottom: 1.5rem;
    }
    
    .card-header {
        font-size: 1.25rem;
        font-weight: 600;
        color: #1D3557;
        border-bottom: 2px solid #F1FAEE;
        padding-bottom: 0.5rem;
        margin-bottom: 1rem;
    }
    
    /* 하단 정보 영역 스타일링 */
    .footer {
        text-align: center;
        margin-top: 4rem;
        padding-top: 2rem;
        border-top: 1px solid #e9ecef;
        font-size: 0.85rem;
        color: #6C757D;
    }
    
    /* 뱃지 라벨 스타일링 */
    .badge {
        padding: 0.25em 0.6em;
        font-size: 75%;
        font-weight: 700;
        border-radius: 10rem;
    }
    .badge-success { background-color: #D8F3DC; color: #1B4332; }
    .badge-warning { background-color: #FEEAFA; color: #7209B7; }
    .badge-danger { background-color: #F8D7DA; color: #721C24; }
    </style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# HOLTROP & MENNEN 저항 계산 코어 엔진
# -------------------------------------------------------------

def calculate_holtrop_resistance(
    Lbp: float,
    B: float,
    T: float,
    Cb: float,
    V_knots: float,
    Cm: float,
    Cwp: float,
    lcb: float,
    c_stern: float,
    has_bulb: bool = False,
    A_bt: float = 0.0,
    h_b: float = 0.0,
    has_transom: bool = False,
    A_t: float = 0.0,
    C_A: float = 0.0004
):
    """
    Holtrop & Mennen (1982/1984) 방법을 사용하여 선박의 저항 성분을 계산합니다.
    단위: 길이는 m, 면적은 m^2, 속도는 knots.
    반환값: Rf, Rv, Rw, Ra, Rt (단위: kN)
    """
    V = V_knots * 0.514444  # Knots를 m/s로 변환
    L = 1.01 * Lbp         # 근사 수선간 수선장 Lwl

    # 배수 용적
    volume = Cb * Lbp * B * T
    if volume <= 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # 중앙 단면 계수 및 프리스매틱 계수
    Cp = Cb / Cm if Cm > 0 else Cb
    Cp = max(0.5, min(Cp, 0.99))
    Cvp = Cb / Cwp if Cwp > 0 else Cb
    Cvp = max(0.5, min(Cvp, 0.99))

    # 런의 길이 계산 (Length of Run)
    denom_lr = 4.0 * Cp - 3.0
    if abs(denom_lr) < 0.01:
        denom_lr = 0.01 if denom_lr >= 0 else -0.01
    LR = L * (1.0 - Cp + (0.06 * Cp * lcb) / denom_lr)
    LR = max(0.1 * L, LR)

    # 유체역학 무차원수 계산
    Fn = V / np.sqrt(GRAVITY * L) if V > 0 else 0.0
    Rn = (V * L) / NU_SEAWATER if V > 0 else 0.0

    # ITTC 1957 마찰 저항 공식
    if Rn > 0:
        Cf = 0.075 / ((np.log10(Rn) - 2.0) ** 2)
    else:
        Cf = 0.0

    # 침수 표면적 (Wetted Surface Area) S
    S = L * (2.0 * T + B) * np.sqrt(Cm) * (0.453 + 0.4425 * Cb - 0.2862 * Cm - 0.003467 * (B/T) + 0.3696 * Cwp)
    if has_bulb:
        S += 2.38 * A_bt / Cb if Cb > 0 else 0.0

    # 점성 형상 계수 (1 + k1)
    c13 = 1.0 + 0.003 * c_stern
    TL = T / L
    if TL > 0.05:
        c12 = (TL) ** 0.2228446
    elif TL > 0.02:
        c12 = 48.20 * ((TL - 0.02) ** 2.078) + 0.479948
    else:
        c12 = 0.479948

    Cp_cap = min(Cp, 0.94)  # 지수 계산 중 음수 밑을 방지하기 위함
    term_cp = (0.95 - Cp_cap) ** -0.521448
    term_lcb = (1.0 - Cp + 0.0225 * lcb) ** 0.6906
    term_lcb = max(0.01, term_lcb)

    form_factor = c13 * (0.93 + c12 * ((B / LR) ** 0.92497) * term_cp * term_lcb)

    # 마찰 저항 및 점성 저항 계산
    Rf = 0.5 * RHO_SEAWATER * (V ** 2) * S * Cf if V > 0 else 0.0
    Rv = Rf * form_factor

    # 조파 저항 계수 계산
    BL = B / L
    if BL < 0.11:
        c7 = 0.229577 * (BL ** 0.33333)
    elif BL <= 0.25:
        c7 = BL
    else:
        c7 = 0.5 - 0.0625 / BL if BL > 0 else 0.5

    # iE (선수 수선면 돌입 반각) 계산
    base_cp_lcb = max(0.001, 1.0 - Cp - 0.0225 * lcb)
    base_cwp = max(0.001, 1.0 - Cwp)
    term_ie = (
        ((L/B) ** 0.80856) * 
        (base_cwp ** 0.30484) * 
        (base_cp_lcb ** 0.6367) * 
        (((LR/B)) ** 0.34574) * 
        (((100.0 * volume) / (L ** 3)) ** 0.16302)
    )
    iE = 1.0 + 89.0 * np.exp(-term_ie)

    # c1 계수
    ang_diff = max(1.0, 90.0 - iE)
    c1 = 2223105.0 * (c7 ** 3.78613) * ((T/B) ** 1.07961) * (ang_diff ** -1.37565)

    # c2 (구형선수 영향 계수)
    if has_bulb and A_bt > 0:
        denom_c3 = B * T * (0.31 * np.sqrt(A_bt) + T - h_b)
        denom_c3 = max(0.01, denom_c3)
        c3 = 0.56 * (A_bt ** 1.5) / denom_c3
        c2 = np.exp(-1.89 * np.sqrt(max(0.0, c3)))
    else:
        c2 = 1.0

    # c5 (침수 선미 영향 계수)
    if has_transom and A_t > 0:
        c5 = max(0.0, 1.0 - 0.8 * A_t / (B * T * Cm))
    else:
        c5 = 1.0

    # c15 계수
    vol_ratio = (L ** 3) / volume
    if vol_ratio < 512.0:
        c15 = -1.69385
    elif vol_ratio <= 1727.0:
        c15 = -1.69385 + (L / (volume ** 0.33333) - 8.0) / 2.36
    else:
        c15 = 0.0

    # c16 계수
    if Cp < 0.8:
        c16 = 8.07981 * Cp - 13.8673 * (Cp ** 2) + 6.984388 * (Cp ** 3)
    else:
        c16 = 1.73014 - 0.7067 * Cp

    # m1, lambda, m2 계수 계산
    m1 = 0.0140407 * (L / T) - 1.75254 * ((volume ** 0.33333) / L) - 4.79323 * (B / L) - c16
    
    if BL < 0.083333:
        lambda_val = 1.446 * Cp - 0.36
    else:
        lambda_val = 1.446 * Cp - 0.03 * (L / B)

    if Fn > 0:
        m2 = c15 * (Cp ** 2) * np.exp(-0.1 * (Fn ** -2))
    else:
        m2 = 0.0

    # 조파 저항 (Wave-making Resistance)
    if Fn > 0:
        exponent = m1 * (Fn ** -0.9) + m2 * np.cos(lambda_val * (Fn ** -2))
        Rw = c1 * c2 * c5 * volume * RHO_SEAWATER * GRAVITY * np.exp(exponent)
    else:
        Rw = 0.0

    # 모형-실선 상관 추가 저항 Ra
    Ra = 0.5 * RHO_SEAWATER * (V ** 2) * S * C_A if V > 0 else 0.0

    # 총 저항 계산
    Rt = Rv + Rw + Ra

    # kN 단위로 변환 후 반환
    return Rf / 1000.0, Rv / 1000.0, Rw / 1000.0, Ra / 1000.0, Rt / 1000.0


# -------------------------------------------------------------
# 앱 레이아웃 & 사이드바 (한국어 번역)
# -------------------------------------------------------------

# 제목 및 설명
st.markdown("<div class='main-title'>선박 저항 계산 대시보드</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>반경험적 Holtrop & Mennen 방법론을 활용한 배수량형 선박의 정수 중 저항 예측 시뮬레이터</div>", unsafe_allow_html=True)

# 주요 선형 제원 설정 사이드바
st.sidebar.markdown("### 🚢 선박 주요 제원 (Ship Particulars)")

Lbp = st.sidebar.slider("수선간장 (Lbp) [m]", 50.0, 300.0, 150.0, 1.0, help="선수 수선과 선미 수선 사이의 선체 수평 거리")
B = st.sidebar.slider("형폭 (B) [m]", 10.0, 50.0, 24.0, 0.5, help="선체의 최대 형 폭")
T = st.sidebar.slider("형흘수 (T) [m]", 2.0, 20.0, 8.5, 0.1, help="물속에 가라앉은 선체의 최대 깊이")
Cb = st.sidebar.slider("방형계수 (Cb)", 0.50, 0.85, 0.70, 0.01, help="배수 용적과 사각 기둥(Lbp * B * T) 부피의 비율")

# 운항 속도 선택
st.sidebar.markdown("### ⚡ 운항 속도 설정")
V_sel = st.sidebar.slider("선속 V [knots]", 10.0, 25.0, 16.0, 0.5, help="해당 설계 속도에서의 구체적인 저항 및 마력 값을 계산합니다.")

# 고급 세부 파라미터 제어 영역
with st.sidebar.expander("🛠️ 상세 제원 및 선형 매개변수"):
    Cm_def = 0.977 + 0.085 * (Cb - 0.6)
    Cm_def = max(0.90, min(Cm_def, 0.995))
    Cm = st.slider("중앙횡단면계수 (Cm)", 0.90, 0.995, Cm_def, 0.005, help="중앙 횡단면적의 조밀함을 타내는 비율")
    
    Cwp_def = 0.18 + 0.86 * Cb
    Cwp_def = max(0.60, min(Cwp_def, 0.95))
    Cwp = st.slider("수선면적계수 (Cwp)", 0.60, 0.95, Cwp_def, 0.005, help="수선면적의 면적 비")
    
    lcb = st.slider("종방향 부심 위치 (LCB) [% Lbp]", -5.0, 5.0, 0.0, 0.1, help="선체 중앙부(Midships) 기준 부심 위치 (선수 방향 +, 선미 방향 -)")
    c_stern = st.selectbox("선미 형상 매개변수 (c_stern)", [-25.0, 0.0, 10.0], index=1, format_func=lambda x: "V형 선미 (-25)" if x == -25 else ("일반형 선미 (0)" if x == 0 else "U형 선미 (10)"))
    
    C_A = st.slider("모형-실선 상관 수정계수 (Ca)", 0.0001, 0.0010, 0.0004, 0.0001, help="선체 표면 거칠기 등을 보정하는 선박 실선 상관계수")

with st.sidebar.expander("🛥️ 특수 부속물 설정"):
    # 구형선수 (Bulbous Bow) 체크박스 및 입력
    has_bulb = st.checkbox("구형선수 (Bulbous Bow) 포함", value=False)
    A_bt = 0.0
    h_b = 0.0
    if has_bulb:
        A_bt = st.number_input("구형선수 단면적 A_bt [m^2]", 1.0, 50.0, 8.0, 0.5)
        h_b = st.number_input("구형선수 중심 높이 h_b [m]", 0.5, T, min(T * 0.4, 3.0), 0.1)
        
    # 침수 선미 (Immersed Transom) 체크박스 및 입력
    has_transom = st.checkbox("침수 선미 (Immersed Transom) 포함", value=False)
    A_t = 0.0
    if has_transom:
        A_t = st.number_input("침수 선미부 면적 A_t [m^2]", 1.0, 100.0, 15.0, 0.5)

# 선택한 선속에 대한 저항 계산 수행
Rf_sel, Rv_sel, Rw_sel, Ra_sel, Rt_sel = calculate_holtrop_resistance(
    Lbp, B, T, Cb, V_sel, Cm, Cwp, lcb, c_stern, has_bulb, A_bt, h_b, has_transom, A_t, C_A
)

# -------------------------------------------------------------
# 메인 레이아웃 및 차트 시각화
# -------------------------------------------------------------

col1, col2 = st.columns([1, 1.3])

with col1:
    st.markdown("<div class='card-header'>📊 계산 결과 메트릭</div>", unsafe_allow_html=True)
    
    # 속도 및 프루드 수 계산
    V_ms = V_sel * 0.514444
    L = 1.01 * Lbp
    Fn = V_ms / np.sqrt(GRAVITY * L)
    
    col_v, col_fn = st.columns(2)
    with col_v:
        st.metric("선박 운항 속도", f"{V_sel} knots", f"{V_ms:.2f} m/s")
    with col_fn:
        st.metric("프루드 수 (Fn)", f"{Fn:.3f}")
        
    st.markdown("---")
    
    # 세부 저항 성분 출력
    col_rf, col_rv = st.columns(2)
    with col_rf:
        st.metric("마찰 저항 (Rf)", f"{Rf_sel:.2f} kN")
    with col_rv:
        st.metric("점성 저항 (Rv)", f"{Rv_sel:.2f} kN", f"형상계수(1+k1): {Rv_sel/Rf_sel:.2f}" if Rf_sel > 0 else "")
        
    col_rw, col_ra = st.columns(2)
    with col_rw:
        st.metric("조파 저항 (Rw)", f"{Rw_sel:.2f} kN")
    with col_ra:
        st.metric("상관 추가 저항 (Ra)", f"{Ra_sel:.2f} kN")
        
    # 총 저항 결과 카드
    st.markdown("""
        <div style='background-color: #1D3557; border-radius: 8px; padding: 1.25rem; text-align: center; color: white; margin-top: 1rem;'>
            <div style='font-size: 0.9rem; font-weight: 300; opacity: 0.8;'>정수 중 총 선체 저항 (Rt)</div>
            <div style='font-size: 2.2rem; font-weight: 700;'>""" + f"{Rt_sel:.2f} kN" + """</div>
            <div style='font-size: 0.95rem; margin-top: 0.5rem; opacity: 0.9;'>""" + f"선박 유효 동력 (Pe): {(Rt_sel * V_ms):.1f} kW / {((Rt_sel * V_ms) * 1.35962):.1f} HP (마력)" + """</div>
        </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("<div class='card-header'>📈 속도 변화에 따른 저항 성분 곡선</div>", unsafe_allow_html=True)
    
    # 10에서 25노트 사이의 속도 데이터 생성
    speeds = np.linspace(10.0, 25.0, 50)
    rf_vals, rv_vals, rw_vals, ra_vals, rt_vals = [], [], [], [], []
    
    for s in speeds:
        rf, rv, rw, ra, rt = calculate_holtrop_resistance(
            Lbp, B, T, Cb, s, Cm, Cwp, lcb, c_stern, has_bulb, A_bt, h_b, has_transom, A_t, C_A
        )
        rf_vals.append(rf)
        rv_vals.append(rv)
        rw_vals.append(rw)
        ra_vals.append(ra)
        rt_vals.append(rt)
        
    # Plotly 차트 객체 정의
    fig = go.Figure()
    
    # 각 저항 데이터 라인 추가
    fig.add_trace(go.Scatter(x=speeds, y=rf_vals, name="마찰 저항 (Rf)", line=dict(color="#A8DADC", width=2, dash="dash")))
    fig.add_trace(go.Scatter(x=speeds, y=rv_vals, name="점성 저항 (Rv)", line=dict(color="#457B9D", width=2)))
    fig.add_trace(go.Scatter(x=speeds, y=rw_vals, name="조파 저항 (Rw)", line=dict(color="#E63946", width=2)))
    fig.add_trace(go.Scatter(x=speeds, y=ra_vals, name="상관 저항 (Ra)", line=dict(color="#E9C46A", width=1.5, dash="dot")))
    fig.add_trace(go.Scatter(x=speeds, y=rt_vals, name="총 저항 (Rt)", line=dict(color="#1D3557", width=3.5)))
    
    # 사용자가 선택한 속도 표시용 마커
    fig.add_trace(go.Scatter(
        x=[V_sel], y=[Rt_sel],
        mode="markers+text",
        name="현재 선택 속도",
        text=[f"{Rt_sel:.1f} kN"],
        textposition="top left",
        marker=dict(color="#1D3557", size=10, line=dict(color="white", width=2))
    ))
    
    # 레이아웃 구성
    fig.update_layout(
        xaxis_title="선속 V [knots]",
        yaxis_title="저항 [kN]",
        hovermode="x unified",
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(showgrid=True, gridcolor="#f1f1f1"),
        yaxis=dict(showgrid=True, gridcolor="#f1f1f1")
    )
    
    st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------------------
# 유효 한계성 범위 점검 영역
# -------------------------------------------------------------

st.markdown("<div class='card-header'>⚖️ Holtrop & Mennen 방법론 유효 한계 검증</div>", unsafe_allow_html=True)
col_v1, col_v2, col_v3, col_v4 = st.columns(4)

# 선장-배수용적비 검증
L_vol_ratio = L / ( (Cb * Lbp * B * T) ** (1/3) )
is_l_vol_valid = 3.9 <= L_vol_ratio <= 14.9

# 형폭-형흘수비 검증
BT_ratio = B / T
is_bt_valid = 2.1 <= BT_ratio <= 4.0

# 선장-형폭비 검증
LB_ratio = L / B
is_lb_valid = 3.9 <= LB_ratio <= 14.9

# 프루드 수 한계 검증
is_fn_valid = Fn <= 0.45

def get_badge(is_valid):
    return "<span class='badge badge-success'>✓ 권장 범위 내부</span>" if is_valid else "<span class='badge badge-warning'>⚠ 통계 한계 벗어남</span>"

with col_v1:
    st.markdown(f"**L / ∇^(1/3) 세장비**: {L_vol_ratio:.2f}<br>{get_badge(is_l_vol_valid)} (기준: 3.9 - 14.9)", unsafe_allow_html=True)
with col_v2:
    st.markdown(f"**B / T 폭-흘수비**: {BT_ratio:.2f}<br>{get_badge(is_bt_valid)} (기준: 2.1 - 4.0)", unsafe_allow_html=True)
with col_v3:
    st.markdown(f"**L / B 길이-폭비**: {LB_ratio:.2f}<br>{get_badge(is_lb_valid)} (기준: 3.9 - 14.9)", unsafe_allow_html=True)
with col_v4:
    st.markdown(f"**프루드 수 (Fn)**: {Fn:.3f}<br>{get_badge(is_fn_valid)} (기준: ≤ 0.45)", unsafe_allow_html=True)

# 방법론 배경 및 상세 설명
with st.expander("📖 Holtrop & Mennen 방법론 상세 정보 및 기술 한계점"):
    st.write("""
        Holtrop & Mennen 방법론은 MARIN(네덜란드 해양연구소)에서 다량의 시험 탱크 모형 시험값과 실선 해상 시운전 실측 데이터를 기반으로 도출해낸 회귀 분석 기반의 동력 예측식입니다.
        
        **주요 한계점 및 유의사항:**
        1. **대상 선종:** 본 계산식은 일반적인 단축(Single-screw) 또는 쌍축(Twin-screw) 배수량형 상선(컨테이너선, 벌크선, 탱커선 등)에 최적화되어 있습니다. 활주형 선형이나 초고속선에는 적합하지 않습니다.
        2. **점성 형상계수:** 선형 형상계수 $(1+k_1)$ 식은 선미부에서 유동 박리가 발생하지 않는다는 가정하에 설계되었습니다. 급격한 선미 변화가 있는 특수선 등은 계산값에 다소 오차가 생길 수 있습니다.
        3. **조파 저항 비선형성:** 프루드 수($Fn$)가 0.45를 초과하는 고속운항 영역에서는 유속에 의한 저항의 급변동 및 선미 잠김(Transom aeration) 현상 등으로 인해 통계식의 오차가 발생합니다. 정밀 설계 단계에서는 전산유체역학(CFD)이나 수조 시험이 요구됩니다.
    """)

# 출처 표기 (학술 논문)
st.markdown("""
    <div class='footer'>
        <strong>학술 참조 출처 (Academic Reference):</strong><br>
        Holtrop, J., & Mennen, G. G. J. (1982). An approximate power prediction method. 
        <em>International Shipbuilding Progress</em>, 29(335), 166-170.
    </div>
""", unsafe_allow_html=True)
