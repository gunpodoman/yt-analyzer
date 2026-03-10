import streamlit as st
from googleapiclient.discovery import build
from groq import Groq
import re
import json
import os
import pandas as pd
import plotly.express as px
from datetime import datetime, timezone

# --- 0. 설정 및 데이터 관리 ---
YT_API_KEY = st.secrets["YT_API_KEY"]
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
HISTORY_FILE = "analysis_history.json"

def save_to_history(channel_name, channel_url, analysis_report, df_json, latest_7_json):
    history = load_history()
    history[channel_name] = {
        "url": channel_url,
        "report": analysis_report,
        "df": df_json,
        "latest_7": latest_7_json,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

# --- 1. 데이터 추출 및 가공 ---
def extract_channel_info(youtube, url):
    if "@" in url:
        handle = url.split("@")[-1].split("/")[0]
        res = youtube.search().list(q=f"@{handle}", type="channel", part="snippet").execute()
        if res['items']:
            return res['items'][0]['id']['channelId'], res['items'][0]['snippet']['title']
    
    match = re.search(r"(UC[a-zA-Z0-9_-]{22})", url)
    if match:
        channel_id = match.group(1)
        res = youtube.channels().list(part="snippet", id=channel_id).execute()
        return channel_id, res['items'][0]['snippet']['title']
    return None, None

def get_channel_data(channel_id):
    youtube = build('youtube', 'v3', developerKey=YT_API_KEY)
    ch_info = youtube.channels().list(part='contentDetails', id=channel_id).execute()
    uploads_id = ch_info['items'][0]['contentDetails']['relatedPlaylists']['uploads']
    
    # 분석의 정확도를 위해 최근 30개 영상 데이터 수집
    res = youtube.playlistItems().list(part='snippet,contentDetails', playlistId=uploads_id, maxResults=30).execute()
    video_ids = [item['contentDetails']['videoId'] for item in res['items']]
    
    stats_res = youtube.videos().list(part='statistics,snippet', id=','.join(video_ids)).execute()
    
    video_data = []
    now = datetime.now(timezone.utc)
    
    for item in stats_res['items']:
        # 업로드 일시 추출 및 경과일 계산
        pub_at_str = item['snippet']['publishedAt']
        pub_at = datetime.strptime(pub_at_str, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        days_since = (now - pub_at).days
        days_since_calc = max(1, days_since) # 오늘 올린 영상의 경우 0일이 되므로 1일로 보정 (0 나누기 방지)
        
        views = int(item['statistics'].get('viewCount', 0))
        likes = int(item['statistics'].get('likeCount', 0))
        
        # 참여율(Engagement Rate) 계산
        eng_rate = round((likes / views * 100), 2) if views > 0 else 0
        
        # 일평균 조회수 계산 (폭발력/확산 속도 지표)
        views_per_day = int(views / days_since_calc)
        
        video_data.append({
            'date': pub_at_str[:10],
            'full_date': pub_at.strftime("%Y-%m-%d %H:%M"),
            'days_since': days_since,
            'title': item['snippet']['title'],
            'views': views,
            'likes': likes,
            'eng_rate': eng_rate,
            'views_per_day': views_per_day
        })
    
    df = pd.DataFrame(video_data)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    
    # 최근 7개 영상 추출
    latest_7 = video_data[:7]
    best_video = max(video_data, key=lambda x: x['views'])
    worst_video = min(video_data, key=lambda x: x['views'])
    
    # 신규: 일평균 조회수가 가장 높은 영상 (가장 폭발적인 영상)
    most_explosive = max(video_data, key=lambda x: x['views_per_day'])
    
    # 비교를 위한 통계 데이터 생성
    overall_avg_views = int(df['views'].mean())
    recent_7_avg_views = int(pd.DataFrame(latest_7)['views'].mean())
    overall_avg_eng = round(df['eng_rate'].mean(), 2)
    
    return df, latest_7, best_video, worst_video, most_explosive, overall_avg_views, recent_7_avg_views, overall_avg_eng

# --- 2. Streamlit UI ---
st.set_page_config(page_title="유튜브 채널 전략 분석 시스템", layout="wide")

st.markdown("""
    <style>
    .report-wrapper { font-size: 1.05rem; line-height: 1.8; color: #2c3e50; }
    table { width: 100%; border-collapse: collapse; margin-top: 20px; margin-bottom: 30px; pointer-events: none; table-layout: fixed; }
    th { background-color: #f1f3f5; font-weight: 700; border: 1px solid #dee2e6; padding: 15px; text-align: center; color: #495057; }
    td { border: 1px solid #dee2e6; padding: 15px; vertical-align: top; word-wrap: break-word; }
    h2, h3 { border-bottom: 2px solid #e9ecef; padding-bottom: 10px; margin-top: 30px; color: #212529; }
    .dataframe-container { font-size: 0.95rem; }
    </style>
""", unsafe_allow_html=True)

st.title("유튜브 채널 전략 심층 분석 솔루션")

channel_input = st.text_input("분석할 채널 URL 또는 핸들을 입력하세요", placeholder="https://www.youtube.com/@ChannelID")

with st.sidebar:
    st.header("분석 이력")
    history = load_history()
    if history:
        selected_history = st.selectbox("불러올 리포트 선택", ["선택 안 함"] + list(history.keys()))
        if selected_history != "선택 안 함" and st.button("데이터 불러오기"):
            st.session_state['report'] = history[selected_history]['report']
            st.session_state['title'] = selected_history
            st.session_state['df'] = pd.read_json(history[selected_history]['df'])
            st.session_state['latest_7'] = json.loads(history[selected_history]['latest_7'])
    else:
        st.write("저장된 분석 이력이 없습니다.")

# --- 3. 분석 실행 및 상태 저장 로직 ---
if st.button("데이터 수집 및 리포트 생성"):
    if not channel_input:
        st.warning("URL을 입력해주세요.")
    else:
        try:
            youtube = build('youtube', 'v3', developerKey=YT_API_KEY)
            with st.spinner("채널 데이터를 수집 중입니다..."):
                c_id, c_title = extract_channel_info(youtube, channel_input)
                
                if c_id:
                    df, latest, best, worst, most_explosive, overall_avg_views, recent_7_avg_views, overall_avg_eng = get_channel_data(c_id)
                    
                    st.session_state['df'] = df
                    st.session_state['title'] = c_title
                    st.session_state['latest_7'] = latest

                    # AI 프롬프트용 데이터 세팅 (폭발력 지표 추가)
                    data_summary = f"채널명: {c_title}\n\n"
                    data_summary += "[채널 종합 지표]\n"
                    data_summary += f"- 최근 30개 영상 평균 조회수: {overall_avg_views}회\n"
                    data_summary += f"- 최근 7개 영상 평균 조회수: {recent_7_avg_views}회\n"
                    data_summary += f"- 평균 시청자 참여율: {overall_avg_eng}%\n\n"
                    
                    data_summary += "[🚨 분석 대상: 최근 7개 영상 목록 - 반드시 이 제목들을 한 글자도 바꾸지 말고 그대로 사용할 것]\n"
                    for i, v in enumerate(latest):
                        data_summary += f"{i+1}. 제목: \"{v['title']}\" (업로드: {v['days_since']}일 전 | 누적 조회수: {v['views']}회 | 일평균 조회수: {v['views_per_day']}회 | 참여율: {v['eng_rate']}%)\n"
                    
                    # 새로운 항목: 가장 폭발적인 영상 데이터 명시
                    data_summary += f"\n[🚀 가장 폭발적인 반응을 이끌어낸 영상 (일평균 조회수 1위)]\n"
                    data_summary += f"영상 제목: \"{most_explosive['title']}\"\n"
                    data_summary += f"업로드 경과일: {most_explosive['days_since']}일 | 누적 조회수: {most_explosive['views']}회 | 일평균 조회수(폭발력): {most_explosive['views_per_day']}회\n"

                    data_summary += f"\n[최고 누적 성과 영상]\n영상 제목: \"{best['title']}\"\n조회수: {best['views']}회 | 일평균 조회수: {best['views_per_day']}회\n"
                    data_summary += f"\n[최저 누적 성과 영상]\n영상 제목: \"{worst['title']}\"\n조회수: {worst['views']}회 | 일평균 조회수: {worst['views_per_day']}회\n"

                    with st.spinner("전문 분석 리포트를 작성 중입니다. 잠시만 기다려주세요..."):
                        client = Groq(api_key=GROQ_API_KEY)
                        
                        prompt = f"""
                        당신은 대한민국 최고 수준의 유튜브 채널 성장 전략 컨설턴트입니다. 
                        아래 제공된 데이터를 바탕으로 채널 운영자에게 실질적인 도움이 되는 심층적이고, 정성적이며, 분량이 풍부한 논리적 리포트를 작성하십시오.

                        [🚨 데이터 무결성 및 언어 사용 절대 원칙 - 위반 시 시스템 오류 발생]
                        1. 100% 순수 한국어 강제: 영어, 한자(漢字), 일본어, 중국어, 아랍어 등 어떠한 외국어도 절대 섞어 쓰지 마십시오. 필수 불가결한 고유명사나 IT 용어도 반드시 자연스러운 한국어 발음으로 표기하십시오.
                        2. 압도적인 분량과 정성스러운 분석: 단순한 수치 나열을 넘어, '왜(Why)' 이런 결과가 나왔는지 깊이 있게 고찰하십시오. 각 항목과 영상마다 최소 3~5문장 이상의 상세하고 정성적인 분석을 제공하십시오.
                        3. 가독성 극대화 (마크다운 적극 활용): 글이 지루하지 않도록 소제목, 굵은 글씨(**강조**), 인용구(>), 글머리 기호(-, *) 등을 조화롭게 배치하여 가독성을 극대화하십시오.
                        4. 영상 제목 절대 보존: 제공된 [분석 대상]의 '영상 제목'은 단 한 글자도 바꾸지 말고 100% 똑같이 복사해서 기재하십시오.
                        5. 금지 기호: 마크다운 오류를 유발하는 이모티콘 및 물결표(~)는 절대 사용하지 마십시오.

                        [리포트 작성 양식 및 필수 요구사항 - 각 항목별로 매우 상세하게 작성할 것]
                        ## 1. 채널 종합 진단 및 트렌드 분석
                        - 전체 평균과 최근 7개 평균 수치를 비교하여 상승세/하락세를 진단하십시오.
                        - 수치에 담긴 의미를 정성적으로 해석하여, 현재 채널의 긍정적 신호와 극복해야 할 과제를 깊이 있게 설명하십시오.

                        ## 2. 단기 폭발력 및 바이럴 요인 심층 분석 (가장 핵심 파트)
                        - [가장 폭발적인 반응을 이끌어낸 영상]의 원본 제목, 누적 조회수, 일평균 조회수를 인용구(>) 형식으로 강조하여 명시하십시오.
                        - 이 영상이 단기간에 폭발한 이유를 다각도(시의성, 대중성, 썸네일/제목의 후킹 요소, 유튜브 알고리즘 노출 등)에서 분석하여 여러 문단으로 상세히 작성하십시오.

                        ## 3. 최근 7개 영상 개별 심층 코멘터리
                        - 7개 영상 모두에 대해 번호, **원본 제목**, 업로드 경과일, 일평균 조회수, 참여율을 명시하십시오.
                        - 단답형 코멘트를 지양하고, 각 영상별 시청자 반응(참여율) 분석, 기획적 장단점 등을 영상당 3~4줄 이상 정성스럽게 작성하십시오. 마크다운 글머리 기호를 사용하여 깔끔하게 정리하십시오.

                        ## 4. 최고 성과 vs 최저 성과 심층 대조 분석
                        - 아래 3열 마크다운 표 구조를 그대로 사용하되, 표 안의 내용도 구체적인 문장으로 꽉 채우십시오.
                        | 분석 기준 | 최고 누적 성과 영상 | 최저 누적 성과 영상 |
                        |---|---|---|
                        | 핵심 지표 | (원본 제목 그대로 기재)<br>조회수: 00회<br>일평균: 00회 | (원본 제목 그대로 기재)<br>조회수: 00회<br>일평균: 00회 |
                        | 유입 및 이탈 사유 | (알고리즘 선택/키워드 성공 요인 상세 서술) | (시청자 외면/썸네일 실패 추측 요인 상세 서술) |
                        | 콘텐츠 기획 평가 | (성공적인 기획 포인트 상세 서술) | (아쉬운 기획 포인트 상세 서술) |

                        ## 5. 성장을 위한 3단계 액션 플랜
                        - 위 분석을 종합하여 당장 실행 가능한 3가지 기획/운영 방향을 제시하십시오.
                        - 단순히 "제목을 잘 쓰세요"가 아니라, 구체적인 예시와 실전적인 가이드를 각 단계별로 풍부하게 서술하십시오.

                        [분석 대상 데이터]
                        {data_summary}
                        """
                        
                        response = client.chat.completions.create(
                            messages=[{"role": "user", "content": prompt}],
                            model="llama-3.3-70b-versatile",
                        )
                        
                        report = response.choices[0].message.content
                        report = re.sub(r'<[^>]+>', '', report) # HTML 태그 강제 제거
                        
                        st.session_state['report'] = report
                        
                        save_to_history(c_title, channel_input, report, df.to_json(date_format='iso'), json.dumps(latest))
                else:
                    st.error("채널 정보를 찾을 수 없습니다. URL이나 핸들을 다시 확인해주세요.")
        except Exception as e:
            st.error(f"오류가 발생했습니다: {e}")

# --- 4. 결과 출력 화면 ---
if 'df' in st.session_state and 'report' in st.session_state and 'latest_7' in st.session_state:
    st.divider()
    
    st.subheader(f"{st.session_state['title']} 성과 지표 추이 (최근 30개)")
    
    fig = px.line(
        st.session_state['df'], 
        x='date', 
        y=['views', 'likes'], 
        markers=True, 
        labels={'value': '수치', 'date': '업로드 날짜', 'variable': '지표'},
        template="plotly_white"
    )
    fig.update_layout(dragmode=False, hovermode=False)
    st.plotly_chart(fig, use_container_width=True, config={'staticPlot': True})
    
    st.divider()

    # 원본 데이터 UI 직접 렌더링 (폭발력 지표 포함)
    st.subheader("📋 분석 대상 원본 데이터 (최근 7개 영상)")
    st.info("※ 아래 표는 YouTube API에서 추출한 원본 데이터이며, '일평균 조회수'는 업로드 이후 하루에 평균적으로 발생한 조회수를 의미합니다.")
    
    display_df = pd.DataFrame(st.session_state['latest_7'])
    # 컬럼 순서 및 내용 업데이트 (일평균 조회수, 업로드 일시 추가)
    display_df = display_df[['full_date', 'days_since', 'title', 'views', 'views_per_day', 'eng_rate']] 
    display_df.columns = ['업로드 일시', '경과일', '영상 제목 (원본)', '누적 조회수', '일평균 조회수(폭발력)', '참여율(%)']
    
    # 숫자 포맷팅 깔끔하게 적용
    st.dataframe(
        display_df.style.format({
            "누적 조회수": "{:,}", 
            "일평균 조회수(폭발력)": "{:,}",
            "참여율(%)": "{:.2f}%"
        }), 
        use_container_width=True, 
        hide_index=True,
    )
    st.divider()
    
    # 마크다운 리포트 출력
    st.markdown('<div class="report-wrapper">', unsafe_allow_html=True)
    st.markdown(st.session_state['report'])
    st.markdown('</div>', unsafe_allow_html=True)