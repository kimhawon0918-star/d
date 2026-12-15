import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ------------------------------------------------------------------
# 1. 페이지 설정
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Where to next? | 나에게 맞는 해외 여행지 찾기",
    page_icon="✈️",
    layout="wide",
)

# ------------------------------------------------------------------
# 2. 디자인 (config.toml의 팔레트를 그대로 사용 + 포인트 컬러 1개)
#    - 서체: Pretendard 단일 패밀리 (굵기와 크기로 위계 구분)
#    - 라벨은 모두 일반 문장형(영문 대문자 장식 없음)
# ------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard.min.css');

    :root {
        --bg: #F6F4EF;
        --surface: #EAE6DD;
        --card: #FBF9F5;
        --ink: #1C1C1C;
        --muted: #5F5B52;
        --line: #D5D0C5;
        --navy: #1A2B4C;
        --ochre: #B8893F;
    }

    html, body, .stApp, .stApp * {
        font-family: 'Pretendard', -apple-system, 'Apple SD Gothic Neo', 'Malgun Gothic', sans-serif;
    }
    .stApp { background-color: var(--bg); color: var(--ink); }
    header[data-testid="stHeader"] { background: transparent; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { max-width: 1080px; padding-top: 2rem; padding-bottom: 4rem; }

    /* 상단 바 */
    .topbar {
        display: flex; justify-content: space-between; align-items: baseline;
        border-bottom: 1px solid var(--line);
        padding-bottom: 12px; margin-bottom: 44px;
        font-size: 0.88rem; color: var(--muted);
    }
    .topbar .brand { font-weight: 800; font-size: 1.05rem; color: var(--navy); letter-spacing: -0.01em; }

    /* 히어로 배너 (사진 + 네이비 오버레이) */
    .hero-banner {
        position: relative; overflow: hidden; border-radius: 16px;
        min-height: 340px; padding: 56px 52px;
        display: flex; flex-direction: column; justify-content: flex-end;
        background-color: var(--navy);
        background-image:
            linear-gradient(100deg, rgba(26,43,76,0.94) 0%, rgba(26,43,76,0.70) 52%, rgba(26,43,76,0.22) 100%),
            url('https://images.unsplash.com/photo-1469854523086-cc02fe5d8800?auto=format&fit=crop&w=1600&q=75');
        background-size: cover; background-position: center;
    }
    .hero-title {
        font-size: 3rem; font-weight: 800; line-height: 1.18;
        letter-spacing: -0.035em; color: #F6F4EF; margin: 0 0 16px 0;
    }
    .hero-sub {
        font-size: 1.05rem; line-height: 1.7; color: #D6DCE5; max-width: 520px;
    }
    .hero-path { position: absolute; top: 34px; right: 48px; width: 300px; height: auto; }

    /* 단계 헤더 */
    .step-head { margin: 52px 0 22px 0; }
    .step-head .step-no {
        display: inline-block; font-size: 0.85rem; font-weight: 700;
        color: var(--navy); border: 2px dashed var(--navy);
        padding: 3px 12px; border-radius: 6px; margin-bottom: 12px;
        transform: rotate(-2deg);
    }
    .step-head .step-title {
        font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; color: var(--ink);
    }
    .step-head .step-desc { font-size: 0.95rem; color: var(--muted); margin-top: 6px; }

    /* 입력 그룹 컨테이너 */
    [class*="st-key-grp"] {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 26px 28px 10px 28px;
        margin-bottom: 18px;
    }
    .group-title { font-size: 1.1rem; font-weight: 700; color: var(--ink); letter-spacing: -0.01em; }
    .group-desc { font-size: 0.88rem; color: var(--muted); margin: 4px 0 22px 0; }

    /* 질문 */
    .q-photo { position: relative; height: 136px; border-radius: 10px; overflow: hidden; background: var(--surface); margin-bottom: 14px; }
    .q-photo img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .q-photo span {
        position: absolute; left: 10px; bottom: 10px;
        background: rgba(251,249,245,0.93); color: var(--navy);
        font-size: 0.76rem; font-weight: 700; padding: 3px 10px; border-radius: 999px;
    }
    .q-title { font-size: 0.98rem; font-weight: 600; line-height: 1.45; color: var(--ink); min-height: 2.9em; }
    .q-anchor {
        display: flex; justify-content: space-between; gap: 14px;
        font-size: 0.8rem; line-height: 1.4; color: var(--muted);
        margin: -6px 0 24px 0;
    }
    .q-anchor span { max-width: 48%; }
    .q-anchor span:last-child { text-align: right; }
    .q-anchor b { color: var(--navy); font-weight: 700; margin-right: 4px; }

    .stNumberInput label p {
        font-size: 0.95rem !important; font-weight: 600 !important; color: var(--ink) !important;
    }
    .tier-note { font-size: 0.85rem; color: var(--muted); margin-top: -6px; }

    /* CTA 버튼 */
    .stButton > button {
        background-color: var(--navy) !important; color: var(--bg) !important;
        border: none !important; border-radius: 8px !important;
        padding: 16px 24px !important; font-size: 1.05rem !important; font-weight: 600 !important;
        margin-top: 10px; transition: background-color 0.15s ease;
    }
    .stButton > button:hover { background-color: #0F1A30 !important; }
    .stButton > button:focus-visible { outline: 3px solid var(--ochre) !important; outline-offset: 2px; }

    /* 결과 영역 */
    .result-head { border-top: 2px solid var(--ink); padding-top: 18px; margin: 56px 0 22px 0; }
    .result-head .result-title { font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; }
    .result-head .result-desc { font-size: 0.92rem; color: var(--muted); margin-top: 6px; }

    .hero-card {
        position: relative; background: var(--navy); color: #F6F4EF; border-radius: 16px;
        padding: 36px 40px 62px 40px; margin-bottom: 20px;
        display: grid; grid-template-columns: 1.05fr 0 1fr; gap: 40px;
    }
    .ticket-cut { position: relative; border-left: 2px dashed rgba(246,244,239,0.35); }
    .ticket-cut::before, .ticket-cut::after {
        content: ""; position: absolute; left: -12px; width: 22px; height: 22px;
        border-radius: 50%; background: var(--bg);
    }
    .ticket-cut::before { top: -47px; }
    .ticket-cut::after { bottom: -73px; }
    .barcode {
        position: absolute; left: 40px; right: 40px; bottom: 20px; height: 22px;
        background: repeating-linear-gradient(90deg,
            rgba(246,244,239,0.55) 0 2px, transparent 2px 5px,
            rgba(246,244,239,0.55) 5px 6px, transparent 6px 11px,
            rgba(246,244,239,0.55) 11px 14px, transparent 14px 17px);
    }
    .rank-pill {
        display: inline-block; border: 1px solid rgba(246,244,239,0.45);
        border-radius: 999px; padding: 3px 12px; font-size: 0.8rem; font-weight: 600; margin-bottom: 16px;
    }
    .hero-city { font-size: 2.2rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.2; margin-bottom: 12px; }
    .hero-desc { font-size: 1rem; line-height: 1.7; color: #D6DCE5; margin-bottom: 24px; }
    .score-row { display: flex; align-items: baseline; gap: 8px; }
    .score-num { font-size: 3.2rem; font-weight: 800; letter-spacing: -0.04em; font-variant-numeric: tabular-nums; line-height: 1; }
    .score-unit { font-size: 0.95rem; color: #D6DCE5; }
    .score-detail { font-size: 0.88rem; color: #C4CCD8; margin-top: 10px; }

    .sub-card {
        position: relative; background: var(--card); border: 1px solid var(--line); border-radius: 14px;
        padding: 28px 30px 62px 30px; margin-bottom: 14px;
    }
    .sub-card .dash { border-top: 2px dashed var(--line); margin: 4px 0 20px 0; }
    .sub-card .barcode {
        left: 30px; right: 30px;
        background: repeating-linear-gradient(90deg,
            rgba(26,43,76,0.45) 0 2px, transparent 2px 5px,
            rgba(26,43,76,0.45) 5px 6px, transparent 6px 11px,
            rgba(26,43,76,0.45) 11px 14px, transparent 14px 17px);
    }
    .sub-card .rank-pill { color: var(--navy); border-color: var(--navy); }
    .sub-card .sub-city { font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; margin-bottom: 8px; }
    .sub-card .sub-desc { font-size: 0.93rem; line-height: 1.65; color: var(--muted); margin-bottom: 18px; }
    .sub-card .score-num { color: var(--navy); font-size: 2.2rem; }
    .sub-card .score-unit { color: var(--muted); }
    .sub-card .score-detail { color: var(--muted); margin-bottom: 20px; }

    /* 취향 비교 막대 */
    .pb { --me: var(--navy); --place: var(--ochre); --track: #E4DFD3; --label: var(--muted); }
    .pb.on-dark { --me: #F6F4EF; --place: #E0B872; --track: rgba(255,255,255,0.14); --label: #C4CCD8; }
    .pb-legend { display: flex; gap: 18px; font-size: 0.8rem; color: var(--label); margin-bottom: 14px; }
    .pb-legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px; vertical-align: -1px; }
    .pb-row { display: grid; grid-template-columns: 74px 1fr 44px; align-items: center; gap: 12px; margin-bottom: 11px; }
    .pb-label { font-size: 0.85rem; color: var(--label); }
    .pb-tracks { display: flex; flex-direction: column; gap: 4px; }
    .pb-track { height: 6px; background: var(--track); border-radius: 3px; overflow: hidden; }
    .pb-fill { height: 100%; border-radius: 3px; }
    .pb-fill.me { background: var(--me); }
    .pb-fill.place { background: var(--place); }
    .pb-val { font-size: 0.8rem; color: var(--label); text-align: right; font-variant-numeric: tabular-nums; }

    .footnote { font-size: 0.8rem; color: var(--muted); line-height: 1.6; margin-top: 8px; }

    @media (max-width: 760px) {
        .hero-banner { padding: 36px 26px; min-height: 280px; }
        .hero-title { font-size: 2.1rem; }
        .hero-path { display: none; }
        .hero-card { grid-template-columns: 1fr; padding: 26px 26px 62px 26px; gap: 28px; }
        .ticket-cut { display: none; }
        .barcode { left: 26px; right: 26px; }
    }
</style>
""", unsafe_allow_html=True)


def H(s: str) -> str:
    """들여쓰기 때문에 마크다운이 코드블록으로 오인하지 않도록 한 줄로 정리"""
    return " ".join(line.strip() for line in s.strip().splitlines())


# ------------------------------------------------------------------
# 3. 예산 구간 변환
# ------------------------------------------------------------------
BUDGET_TIERS = {
    1: "절약형 (80만 원 미만)",
    2: "실속형 (80~130만 원)",
    3: "표준형 (130~200만 원)",
    4: "여유형 (200~300만 원)",
    5: "프리미엄형 (300만 원 이상)",
}


def budget_to_score(budget_manwon):
    if budget_manwon < 80:
        return 1
    elif budget_manwon < 130:
        return 2
    elif budget_manwon < 200:
        return 3
    elif budget_manwon < 300:
        return 4
    return 5


# ------------------------------------------------------------------
# 4. 데이터셋 및 모델 학습
# ------------------------------------------------------------------
PREF_COLS = ["휴양", "액티비티", "음식", "관광", "쇼핑", "자연도심", "이색대중", "비행시간"]
PREF_LABELS = ["휴양", "액티비티", "음식", "관광", "쇼핑", "자연 풍경", "이색 여행지", "비행시간"]


@st.cache_resource
def build_and_train_model():
    cities_data = [
        ["일본 · 후쿠오카", 6, 3, 9, 5, 8, 3, 1, 1, 1, 35, "비행기 타자마자 내리는 초단거리. 온천에서 피로 풀고 라멘·모츠나베 먹방에 쇼핑까지 가볍게 다녀오기 딱 좋은 곳."],
        ["일본 · 오사카 / 교토", 3, 6, 10, 9, 8, 3, 1, 2, 2, 26, "먹거리, 유니버설스튜디오, 교토의 고즈넉한 분위기까지 어느 하나 빠지는 게 없는 실패 없는 여행지."],
        ["일본 · 도쿄", 2, 5, 9, 8, 10, 1, 2, 2, 2, 25, "힙한 편집숍과 최신 트렌드 쇼핑, 미쉐린 맛집까지 도시의 세련된 에너지를 제대로 느낄 수 있는 곳."],
        ["일본 · 삿포로", 7, 8, 9, 6, 5, 9, 4, 3, 3, 32, "영화 같은 설경 속 노천온천과 스키, 신선한 털게와 스프카레까지 계절 감성이 살아있는 힐링 스팟."],
        ["일본 · 마쓰야마 / 다카마쓰", 8, 4, 8, 6, 5, 7, 7, 1, 1, 38, "북적이는 대도시 대신 조용한 일본 소도시 감성을 원한다면 정답. 가성비 좋은 온천과 우동 투어가 매력적."],
        ["일본 · 가마쿠라 / 요코하마", 5, 5, 9, 8, 8, 5, 6, 2, 2, 27, "도쿄 근교의 탁 트인 바다 기차 감성과 세련된 항구 야경을 동시에 즐길 수 있는 감성 코스."],
        ["중국 · 상하이", 2, 5, 8, 9, 9, 1, 4, 2, 1, 26, "무비자로 훌쩍 떠나는 초근거리 대도시. 화려한 외탄 야경부터 디즈니랜드, 트렌디한 카페 거리까지 완벽."],
        ["중국 · 베이징", 2, 5, 8, 10, 6, 3, 4, 2, 1, 42, "만리장성과 자금성 등 스케일이 다른 역사 유적과 본토 요리를 합리적인 예산으로 경험할 수 있는 곳."],
        ["중국 · 칭다오", 6, 3, 9, 6, 6, 4, 4, 1, 1, 33, "비행 1시간 20분컷. 시원한 칭다오 맥주와 양꼬치, 유럽풍 해안 산책로를 즐기는 가성비 미식 여행."],
        ["중국 · 장가계", 5, 8, 6, 10, 2, 10, 7, 3, 2, 55, "현실감이 없을 정도로 웅장한 대자연 협곡과 케이블카 절경. 체력 부담은 적고 만족도는 최상인 코스."],
        ["중국 · 충칭 / 청두", 2, 5, 10, 9, 7, 2, 8, 3, 1, 25, "사이버펑크 영화 속 같은 입체 야경과 마라·훠궈 본고장의 강렬한 맛을 찾는 사람들을 위한 이색 핫플."],
        ["대만 · 타이베이", 4, 5, 10, 7, 7, 4, 2, 3, 2, 28, "야시장 길거리 음식 천국과 예스진지 근교 투어, 친절한 분위기까지 첫 자유여행으로도 손색없는 곳."],
        ["홍콩", 2, 4, 9, 7, 10, 1, 3, 4, 3, 30, "화려한 스카이라인 야경과 딤섬 미식, 골목마다 숨은 감성 스팟과 쇼핑을 한 번에 즐기는 도시."],
        ["몽골 · 울란바토르 / 테를지", 6, 10, 4, 6, 2, 10, 10, 4, 2, 26, "밤하늘에 쏟아지는 은하수 아래 게르 숙박, 끝없는 초원 승마와 사막 투어까지 평생 기억에 남을 이색 모험."],
        ["베트남 · 다낭 / 호이안", 9, 5, 8, 6, 4, 7, 1, 5, 1, 38, "착한 물가로 누리는 5성급 리조트 호캉스와 1일 1마사지, 저녁엔 호이안의 로맨틱한 등불 야경까지."],
        ["베트남 · 나트랑 / 푸꾸옥", 10, 8, 7, 3, 3, 9, 3, 5, 2, 32, "에메랄드빛 바다 앞 프라이빗 풀빌라 휴양과 스노클링·호핑투어를 완벽하게 결합한 휴양지."],
        ["태국 · 방콕", 5, 5, 9, 8, 9, 2, 2, 6, 2, 28, "화려한 왕궁 관광, 활기찬 야시장 먹거리, 대형 쇼핑몰과 루프탑 바까지 여행의 모든 재미가 모인 곳."],
        ["태국 · 치앙마이", 8, 6, 8, 6, 5, 8, 6, 6, 1, 30, "초록빛 자연 속 감성 카페 투어와 여유로운 로컬 라이프, 한 달 살기 성지로 불리는 힐링 도시."],
        ["필리핀 · 세부 / 보홀", 9, 10, 5, 2, 3, 10, 4, 4, 1, 27, "투명한 바닷속 고래상어·거북이와 함께하는 스노클링과 다이빙, 물놀이 액티비티를 좋아한다면 무조건 여기."],
        ["인도네시아 · 발리", 10, 8, 7, 5, 5, 9, 4, 7, 3, 31, "우붓의 정글 풀빌라 힐링부터 짱구·꾸따의 서핑과 비치클럽까지, 휴양과 액티비티의 완벽한 조화."],
        ["말레이시아 · 코타키나발루", 9, 7, 7, 4, 4, 9, 4, 5, 2, 36, "황홀한 세계 3대 석양과 신비로운 반딧불이 투어, 조용하고 여유롭게 쉬어가기 좋은 휴양지."],
        ["라오스 · 방비엥 / 루앙프라방", 7, 9, 6, 6, 2, 9, 8, 5, 1, 24, "에메랄드빛 블루라군 카약·짚라인 액티비티와 고즈넉한 사원 마을이 어우러진 청춘 감성 여행지."],
        ["싱가포르", 5, 7, 8, 8, 9, 2, 3, 6, 3, 34, "깔끔하고 안전한 도시 인프라 속에서 유니버설스튜디오, 가든스바이더베이 야경, 쇼핑을 쾌적하게 즐기는 곳."],
        ["미국 · 괌", 10, 7, 5, 2, 7, 9, 2, 4, 3, 40, "비행 4시간 거리의 미국령 휴양지. 오픈카 해안 드라이브와 리조트 물놀이, 아울렛 쇼핑까지 한 번에."],
        ["카자흐스탄 · 알마티", 6, 9, 5, 7, 3, 10, 10, 6, 2, 28, "중앙아시아의 스위스라 불리는 숨은 보석. 만년설 산맥과 에메랄드빛 협곡 트레킹을 즐기는 이색 대자연."],
        ["튀르키예 · 이스탄불 / 카파도키아", 4, 9, 8, 9, 6, 7, 8, 9, 3, 33, "기암괴석 위로 떠오르는 수백 개의 열기구 풍경과 동서양 문명이 교차하는 압도적인 역사 유적."],
        ["체코 · 프라하", 5, 4, 7, 10, 6, 4, 5, 9, 4, 31, "붉은 지붕의 중세 동화 속 풍경과 낭만적인 카를교 야경, 물보다 싼 현지 맥주를 즐기는 유럽 감성."],
        ["스페인 · 바르셀로나", 6, 6, 9, 9, 7, 5, 4, 10, 4, 30, "가우디의 경이로운 건축 예술과 지중해 해변의 여유, 밤늦게까지 이어지는 타파스 미식 여행."],
        ["이탈리아 · 로마 / 피렌체", 3, 4, 10, 10, 8, 3, 3, 10, 4, 35, "발길 닿는 곳마다 유적지인 살아있는 박물관. 본고장 파스타·젤라또와 르네상스 예술의 정점."],
        ["포르투갈 · 리스본 / 포르투", 7, 4, 9, 9, 6, 6, 7, 10, 4, 34, "노란 트램과 대서양의 붉은 노을, 따뜻한 에그타르트와 포트와인이 어우러진 가장 낭만적인 남유럽."],
        ["크로아티아 · 두브로브니크", 8, 6, 7, 9, 4, 8, 7, 10, 4, 37, "아드리아해의 보석 같은 푸른 바다 휴양과 웅장한 중세 성벽 산책을 동시에 누리는 유럽 휴양지."],
        ["프랑스 · 파리", 3, 3, 9, 10, 10, 2, 2, 10, 5, 32, "루브르·에펠탑의 예술적 낭만부터 미식과 하이엔드 쇼핑까지, 모두가 꿈꾸는 클래식 유럽의 정석."],
        ["영국 · 런던", 2, 4, 6, 10, 10, 2, 3, 10, 5, 31, "대영박물관과 웨스트엔드 뮤지컬 등 깊이 있는 문화 예술과 감각적인 빈티지·명품 쇼핑의 중심."],
        ["스위스 · 인터라켄", 7, 10, 4, 8, 3, 10, 5, 10, 5, 35, "그림 같은 알프스 설산 하이킹과 패러글라이딩, 대자연이 주는 경이로움을 온몸으로 느끼는 곳."],
        ["핀란드 · 로바니에미 / 헬싱키", 8, 9, 5, 7, 4, 10, 9, 9, 5, 34, "밤하늘을 수놓는 신비로운 오로라 관측과 북유럽 정통 사우나, 고요한 숲속 힐링이 있는 겨울 왕국."],
        ["미국 · 뉴욕", 1, 6, 8, 9, 10, 1, 3, 10, 5, 29, "브로드웨이 뮤지컬, 현대미술관, 센트럴파크와 세계 패션 트렌드의 심장부를 경험하는 가장 역동적인 도시."],
        ["미국 · 하와이 (호놀룰루)", 10, 8, 7, 4, 8, 9, 3, 8, 5, 36, "완벽한 날씨 속 와이키키 해변 휴양, 서핑·화산 트레킹에 대형 아울렛 쇼핑까지 갖춘 지상낙원."],
        ["호주 · 시드니", 7, 8, 7, 8, 6, 8, 4, 9, 4, 35, "오페라하우스 항구 도시의 여유와 블루마운틴 대자연 트레킹을 한 번에 누리는 청정 여행지."],
        ["뉴질랜드 · 퀸스타운", 7, 10, 5, 7, 3, 10, 8, 10, 5, 32, "번지점프·제트보트·빙하 트레킹 등 압도적인 대자연 속에서 짜릿한 액티비티를 즐기는 모험의 성지."],
        ["캐나다 · 밴프 / 로키", 8, 9, 5, 8, 4, 10, 8, 10, 5, 45, "비현실적인 에메랄드빛 호수와 웅장한 로키 산맥을 따라 달리며 대자연 속에서 완전히 쉬어가는 코스."],
    ]

    columns = ["도시", "휴양", "액티비티", "음식", "관광", "쇼핑", "자연도심", "이색대중", "비행시간", "물가등급", "적정연령", "설명"]
    base_df = pd.DataFrame(cities_data, columns=columns)

    np.random.seed(42)
    augmented_rows = []
    for _, row in base_df.iterrows():
        for _ in range(50):
            features = [
                np.clip(row["휴양"] + np.random.normal(0, 1.1), 1, 10),
                np.clip(row["액티비티"] + np.random.normal(0, 1.1), 1, 10),
                np.clip(row["음식"] + np.random.normal(0, 1.1), 1, 10),
                np.clip(row["관광"] + np.random.normal(0, 1.1), 1, 10),
                np.clip(row["쇼핑"] + np.random.normal(0, 1.1), 1, 10),
                np.clip(row["자연도심"] + np.random.normal(0, 1.1), 1, 10),
                np.clip(row["이색대중"] + np.random.normal(0, 1.1), 1, 10),
                np.clip(row["비행시간"] + np.random.normal(0, 1.0), 1, 10),
                np.clip(row["물가등급"] + np.random.normal(0, 0.4), 1, 5),
                np.clip(row["적정연령"] + np.random.normal(0, 8.0), 15, 75),
                row["도시"],
            ]
            augmented_rows.append(features)

    feature_cols = PREF_COLS + ["물가등급", "나이"]
    train_df = pd.DataFrame(augmented_rows, columns=feature_cols + ["도시"])

    X = train_df[feature_cols]
    y = train_df["도시"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42)),
    ])
    model.fit(X, y)
    return model, base_df.set_index("도시")


model, city_df = build_and_train_model()


# ------------------------------------------------------------------
# 5. 화면 구성 헬퍼
# ------------------------------------------------------------------
def step_header(step_no, title, desc):
    st.markdown(H(f"""
        <div class="step-head">
            <span class="step-no">{step_no}단계</span>
            <div class="step-title">{title}</div>
            <div class="step-desc">{desc}</div>
        </div>
    """), unsafe_allow_html=True)


def group_header(title, desc):
    st.markdown(H(f"""
        <div class="group-title">{title}</div>
        <div class="group-desc">{desc}</div>
    """), unsafe_allow_html=True)


def _img(photo_id):
    return f"https://images.unsplash.com/{photo_id}?auto=format&fit=crop&w=700&q=75"


# 질문별 대표 사진 (사진이 안 뜨면 해당 photo ID만 다른 것으로 교체하세요)
PHOTOS = {
    "relax": (_img("photo-1566073771259-6a8506099945"), "휴양 · 호캉스"),        # 리조트 수영장
    "activity": (_img("photo-1502680390469-be75c86b636f"), "액티비티 · 체험"),   # 서핑
    "nature": (_img("photo-1464822759023-fed622ff2c3b"), "자연 · 도시 풍경"),    # 설산
    "food": (_img("photo-1504674900247-0877df9cc836"), "미식 · 맛집"),           # 음식
    "sightseeing": (_img("photo-1499856871958-5b9627545d1a"), "관광 · 랜드마크"), # 파리
    "shopping": (_img("photo-1483985988355-763728e1935b"), "쇼핑"),              # 쇼핑
    "novelty": (_img("photo-1527631746610-bca00a040d60"), "대중성 · 이색"),      # 이색 여행지
    "flight": (_img("photo-1436491865332-7a61a109cc05"), "비행시간"),            # 비행기 날개
}


def pref_slider(col, key, question, low, high, default):
    """사진 → 질문 문장 → 슬라이더 → 양 끝 기준 설명 순서로 한 덩어리로 표시"""
    img_url, chip = PHOTOS[key]
    with col:
        st.markdown(H(f"""
            <div class="q-photo">
                <img src="{img_url}" alt="{chip}" loading="lazy">
                <span>{chip}</span>
            </div>
        """), unsafe_allow_html=True)
        st.markdown(H(f'<div class="q-title">{question}</div>'), unsafe_allow_html=True)
        value = st.slider(question, 1, 10, default, key=key, label_visibility="collapsed")
        st.markdown(H(f"""
            <div class="q-anchor">
                <span><b>1</b>{low}</span>
                <span><b>10</b>{high}</span>
            </div>
        """), unsafe_allow_html=True)
    return value


def profile_bars(user_vals, city_vals, dark=False):
    rows = ""
    for label, u, c in zip(PREF_LABELS, user_vals, city_vals):
        rows += (
            f'<div class="pb-row"><span class="pb-label">{label}</span>'
            f'<div class="pb-tracks">'
            f'<div class="pb-track"><div class="pb-fill me" style="width:{u * 10}%"></div></div>'
            f'<div class="pb-track"><div class="pb-fill place" style="width:{c * 10}%"></div></div>'
            f'</div><span class="pb-val">{u} / {c}</span></div>'
        )
    legend = (
        '<div class="pb-legend">'
        '<span><i style="background:var(--me)"></i>나의 취향</span>'
        '<span><i style="background:var(--place)"></i>이 여행지의 특성</span>'
        '</div>'
    )
    return f'<div class="pb{" on-dark" if dark else ""}">{legend}{rows}</div>'


def budget_fit(user_grade, city_grade):
    diff = city_grade - user_grade
    if diff < 0:
        return "예산에 여유가 있어요", 100
    if diff == 0:
        return "예산에 맞아요", 100
    if diff == 1:
        return "예산이 다소 빠듯해요", 65
    return "예산을 늘려야 해요", 30


# ------------------------------------------------------------------
# 6. 상단 영역
# ------------------------------------------------------------------
st.markdown(H("""
    <div class="topbar">
        <span class="brand">Where to next?</span>
        <span>40개 여행지 데이터 기반 추천</span>
    </div>
"""), unsafe_allow_html=True)

st.markdown(H("""
    <div class="hero-banner">
        <svg class="hero-path" viewBox="0 0 320 120" fill="none">
            <path d="M6 104 C 90 8, 210 8, 296 72" stroke="#F6F4EF" stroke-opacity="0.6" stroke-width="2" stroke-dasharray="6 9" stroke-linecap="round"/>
            <circle cx="6" cy="104" r="5" fill="#F6F4EF"/>
            <text x="292" y="70" font-size="26" fill="#F6F4EF" transform="rotate(38 296 72)">✈</text>
        </svg>
        <div class="hero-title">나에게 맞는<br>해외 여행지 찾기</div>
        <div class="hero-sub">
            나이와 예산, 그리고 여행 취향 8가지를 입력하면
            전 세계 40개 여행지 중 가장 잘 맞는 3곳을 추천해 드립니다.
            소요 시간은 약 1분입니다.
        </div>
    </div>
"""), unsafe_allow_html=True)

# ------------------------------------------------------------------
# 7. 1단계: 기본 정보
# ------------------------------------------------------------------
step_header(1, "기본 정보", "연령대와 예산에 맞는 여행지를 우선적으로 고려합니다.")

col_a, col_b = st.columns(2, gap="large")
with col_a:
    age = st.number_input("만 나이", min_value=15, max_value=85, value=23, step=1)
with col_b:
    budget_manwon = st.number_input(
        "1인 총 예산 (만 원)", min_value=30, max_value=1000, value=120, step=10,
        help="항공권, 숙박, 현지 경비를 모두 합친 금액으로 입력해 주세요.",
    )
    user_grade = budget_to_score(budget_manwon)
    st.markdown(
        H(f'<div class="tier-note">입력한 예산은 <b>{BUDGET_TIERS[user_grade]}</b> 구간으로 분류됩니다.</div>'),
        unsafe_allow_html=True,
    )

# ------------------------------------------------------------------
# 8. 2단계: 여행 취향
# ------------------------------------------------------------------
step_header(2, "여행 취향", "각 질문에 대해 본인에게 가장 가까운 정도를 1~10점으로 선택해 주세요.")

with st.container(key="grp1"):
    group_header("어떤 여행을 원하시나요?", "여행의 전반적인 성격을 결정하는 질문입니다.")
    c1, c2, c3 = st.columns(3, gap="large")
    relax = pref_slider(c1, "relax", "여행 중 쉬는 시간은 얼마나 중요한가요?",
                        "일정이 꽉 찬 편이 좋아요", "리조트·해변에서 쉬는 게 핵심이에요", 6)
    activity = pref_slider(c2, "activity", "직접 몸을 움직이는 체험을 얼마나 넣고 싶으세요?",
                           "구경과 산책이면 충분해요", "서핑·트레킹·테마파크는 꼭 하고 싶어요", 6)
    nature_urban = pref_slider(c3, "nature", "머물고 싶은 풍경은 어느 쪽에 가까운가요?",
                               "야경과 빌딩숲이 있는 도시", "산·바다·설원 같은 대자연", 5)

with st.container(key="grp2"):
    group_header("무엇을 즐기고 싶으세요?", "일정에서 비중을 두고 싶은 활동을 알려 주세요.")
    c1, c2, c3 = st.columns(3, gap="large")
    food = pref_slider(c1, "food", "현지 음식은 여행에서 얼마나 큰 비중을 차지하나요?",
                       "식사는 간단히 해결해도 돼요", "맛집 방문이 여행의 목적이에요", 8)
    sightseeing = pref_slider(c2, "sightseeing", "유적지·박물관·랜드마크 방문은 얼마나 중요한가요?",
                              "굳이 찾아가지 않아도 돼요", "대표 명소는 모두 보고 싶어요", 7)
    shopping = pref_slider(c3, "shopping", "쇼핑에 시간과 예산을 얼마나 쓸 계획인가요?",
                           "기념품 정도면 충분해요", "쇼핑몰·아울렛 방문이 주요 일정이에요", 6)

with st.container(key="grp3"):
    group_header("어떤 여행지가 편하신가요?", "여행지의 대중성과 이동 부담에 대한 질문입니다.")
    c1, c2 = st.columns(2, gap="large")
    novelty = pref_slider(c1, "novelty", "여행지의 대중성은 어느 쪽이 편하신가요?",
                          "후기가 많고 검증된 인기 여행지", "아직 덜 알려진 새로운 여행지", 5)
    flight = pref_slider(c2, "flight", "편도 기준 어느 정도의 비행시간까지 감수할 수 있나요?",
                         "3시간 이내", "12시간 이상도 괜찮아요", 4)

if st.button("추천 결과 보기", use_container_width=True):
    st.session_state["show_result"] = True

# ------------------------------------------------------------------
# 9. 결과
#    1) 랜덤포레스트가 상위 10개 후보를 추림
#    2) 후보별 '취향 일치도(80%) + 예산 적합도(20%)'로 최종 순위 결정
# ------------------------------------------------------------------
if st.session_state.get("show_result"):
    user_prefs = [relax, activity, food, sightseeing, shopping, nature_urban, novelty, flight]

    input_df = pd.DataFrame(
        [user_prefs + [user_grade, age]],
        columns=PREF_COLS + ["물가등급", "나이"],
    )
    probs = model.predict_proba(input_df)[0]
    classes = model.classes_
    cand_idx = np.argsort(probs)[::-1][:10]

    scored = []
    for i in cand_idx:
        name = classes[i]
        city_vals = [int(city_df.loc[name, c]) for c in PREF_COLS]
        taste = 100 * (1 - np.mean(np.abs(np.array(user_prefs) - np.array(city_vals))) / 9)
        b_label, b_score = budget_fit(user_grade, int(city_df.loc[name, "물가등급"]))
        total = 0.8 * taste + 0.2 * b_score
        scored.append({
            "name": name, "city_vals": city_vals, "taste": taste,
            "b_label": b_label, "total": total, "desc": city_df.loc[name, "설명"],
            "prob": probs[i],
        })
    scored.sort(key=lambda d: d["total"], reverse=True)
    top3 = scored[:3]

    st.markdown(H("""
        <div class="result-head">
            <div class="result-title">추천 여행지 3곳</div>
            <div class="result-desc">입력하신 취향과 예산을 종합해 적합도가 높은 순서로 정리했습니다.</div>
        </div>
    """), unsafe_allow_html=True)

    best = top3[0]
    st.markdown(H(f"""
        <div class="hero-card">
            <div>
                <div class="rank-pill">추천 1위</div>
                <div class="hero-city">{best['name']}</div>
                <div class="hero-desc">{best['desc']}</div>
                <div class="score-row">
                    <span class="score-num">{best['total']:.0f}</span>
                    <span class="score-unit">% 종합 적합도</span>
                </div>
                <div class="score-detail">취향 일치 {best['taste']:.0f}%  ·  {best['b_label']}</div>
            </div>
            <div class="ticket-cut"></div>
            <div>{profile_bars(user_prefs, best['city_vals'], dark=True)}</div>
            <div class="barcode"></div>
        </div>
    """), unsafe_allow_html=True)

    r_col1, r_col2 = st.columns(2, gap="large")
    for rank, col_box in zip([1, 2], [r_col1, r_col2]):
        item = top3[rank]
        with col_box:
            st.markdown(H(f"""
                <div class="sub-card">
                    <div class="rank-pill">추천 {rank + 1}위</div>
                    <div class="sub-city">{item['name']}</div>
                    <div class="sub-desc">{item['desc']}</div>
                    <div class="score-row">
                        <span class="score-num">{item['total']:.0f}</span>
                        <span class="score-unit">% 종합 적합도</span>
                    </div>
                    <div class="score-detail">취향 일치 {item['taste']:.0f}%  ·  {item['b_label']}</div>
                    <div class="dash"></div>
                    {profile_bars(user_prefs, item['city_vals'])}
                    <div class="barcode"></div>
                </div>
            """), unsafe_allow_html=True)

    with st.expander("추천 방식과 모델 상세 보기"):
        st.markdown(
            "- **1단계 후보 선별**: 여행지 40곳의 특성에 변동을 준 2,000건의 학습 데이터로 "
            "랜덤포레스트 모델을 학습하고, 입력값과 가장 유사한 상위 10개 여행지를 선별합니다.\n"
            "- **2단계 최종 순위**: 후보별로 '취향 일치도(80%)'와 '예산 적합도(20%)'를 합산해 순위를 정합니다.\n"
            "- **취향 일치도**: 8개 항목에서 내 점수와 여행지 점수의 평균 차이가 작을수록 높아집니다."
        )
        chart_df = pd.DataFrame({
            "여행지": [d["name"] for d in sorted(scored, key=lambda d: d["prob"], reverse=True)[:5]],
            "모델 예측 확률(%)": [round(d["prob"] * 100, 1) for d in sorted(scored, key=lambda d: d["prob"], reverse=True)[:5]],
        }).set_index("여행지")
        st.bar_chart(chart_df, color="#1A2B4C")
        st.caption(f"만 {age}세 · 예산 {budget_manwon}만 원 조건으로 분석한 결과입니다.")

    st.markdown(H("""
        <div class="footnote">
            여행지별 점수는 프로젝트용으로 정리한 정성 평가 기준이며, 실제 항공권 가격과 현지 물가, 비행시간은 시기와 노선에 따라 다를 수 있습니다.
        </div>
    """), unsafe_allow_html=True)