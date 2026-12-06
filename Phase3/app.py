"""SarcasmLens V2: public-safe research demonstration."""
import sys
from pathlib import Path
import time
import pandas as pd
import plotly.express as px
import streamlit as st
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from inference import load_model,predict,MAX_CHARS
from app_utils import LABELS,COLORS,EXAMPLES,EXAMPLE_SOURCES,linguistic_indicators
st.set_page_config(page_title='SarcasmLens',page_icon='🔎',layout='wide')
st.markdown('<style>'+ (ROOT/'assets/style.css').read_text(encoding='utf-8')+'</style>',unsafe_allow_html=True)
@st.cache_resource
def get_model(): return load_model()
def chart(df,x,y,**kwargs):
    fig=px.bar(df,x=x,y=y,**kwargs)
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig,use_container_width=True)
st.caption('RESEARCH PROTOTYPE  /  V2.0')
st.title('SarcasmLens')
st.markdown('Context-aware sarcasm detection in Turkish–English fan discourse')
a,b,c=st.columns(3)
a.metric('Historical test Macro-F1','52.27%'); b.metric('Sarcastic F1','50.00%'); c.metric('Local CPU latency','3.64 ms')
st.caption('Retrospective evaluation • 160 test samples • only 2 sarcastic samples • not independent validation')
page=st.radio('Navigation',['Detector','Dataset','Evaluation','Model Comparison','About'],horizontal=True,label_visibility='collapsed')
if page=='Detector':
    st.header('Analyze a conversation')
    st.caption('Selected illustrative and historical test examples demonstrate model behavior, not independent generalization. The Sarcastic example contains strong language and discusses a fatal road accident.')
    def choose_example(name):
        p,r,_=EXAMPLES[name]; st.session_state.parent=p; st.session_state.reply=r; st.session_state.example=name; st.session_state.pop('result',None)
    cols=st.columns(4)
    for col,name in zip(cols,EXAMPLES): col.button(name,on_click=choose_example,args=(name,),use_container_width=True)
    def changed():
        st.session_state.pop('result',None); st.session_state.pop('example',None)
    parent=st.text_area('Parent comment (optional)',key='parent',max_chars=MAX_CHARS,on_change=changed,height=100)
    reply=st.text_area('Code-switched reply',key='reply',max_chars=MAX_CHARS,on_change=changed,height=130)
    selected = st.session_state.get('example')
    if selected in EXAMPLE_SOURCES:
        st.caption('Example source: ' + EXAMPLE_SOURCES[selected])
        if selected == 'Sarcastic':
            st.warning('Content notice: strong language and discussion of a fatal road accident. This selected historical example is outside fan discourse.')
    if st.button('Analyze conversation',type='primary',use_container_width=True):
        st.session_state.pop('result',None)
        try:
            if not reply.strip() or not any(c.isalnum() for c in reply): raise ValueError('Enter a reply containing letters or numbers.')
            model,meta=get_model(); start=time.perf_counter(); result=predict(model,parent,reply); result['server_ms']=(time.perf_counter()-start)*1000
            st.session_state.result=result
        except ValueError as e: st.error(str(e))
        except Exception: st.error('Model unavailable. Check the model files, checksums and installed dependency versions.')
    result=st.session_state.get('result')
    if result:
        st.subheader('Prediction results')
        a,b,c=st.columns(3); a.metric('Predicted class',result['prediction'].capitalize()); b.metric('Estimated probability',f"{result['confidence']:.1%}"); c.metric('Server prediction time',f"{result['server_ms']:.2f} ms")
        st.caption('Uncalibrated model probabilities; not a guarantee of correctness. Server time excludes network, model loading and browser rendering.')
        scores=sorted(result['probabilities'].values(),reverse=True)
        if scores[0]-scores[1]<.1: st.warning('Close model scores: interpret this prediction cautiously. This is a heuristic, not calibrated uncertainty.')
        if result['context_missing']: st.warning('No parent context supplied; interpretation may be less reliable.')
        if selected in EXAMPLES:
            expected = EXAMPLES[selected][2]
            label_type = 'Historical ground-truth label' if selected == 'Sarcastic' else 'Illustrative intended label'
            message = f'{label_type}: {expected.capitalize()}. '
            if expected == result['prediction']:
                st.success(message + 'Prediction matches the reference label.')
            else:
                st.warning(message + 'Prediction does not match the reference label — a useful failure example.')
        df=pd.DataFrame({'Class':LABELS,'Probability':[result['probabilities'][k]*100 for k in LABELS]})
        chart(df,'Class','Probability',color='Class',color_discrete_sequence=COLORS,range_y=[0,100])
        st.subheader('Linguistic indicators')
        st.caption('Heuristic cues, not feature attribution or proof of sarcasm. Absence does not rule out sarcasm.')
        st.dataframe(pd.DataFrame([{'Indicator':k,'Detected':'Yes' if v else 'No'} for k,v in linguistic_indicators(parent,reply).items()]),hide_index=True,use_container_width=True)
    st.info('The model missed all 30 intended sarcastic examples in the illustrative challenge set. It also missed all 200 additional authored sarcasm combinations. The successful historical example was deliberately selected and does not establish generalization. High scores can still be wrong.')
    st.caption('Do not enter private or identifying information. The app does not intentionally persist submitted text.')
elif page=='Dataset':
    st.header('Dataset and annotation')
    st.caption('Aggregate statistics from the project experiments. One selected historical conversation is available on the Detector page.')
    df=pd.DataFrame({'Class':LABELS,'Train':[528,106,6],'Test':[132,26,2]})
    chart(df.melt('Class',var_name='Split',value_name='Samples'),'Class','Samples',color='Split',barmode='group')
    a,b,c=st.columns(3); a.metric('Original samples',800); b.metric('Annotators',5); c.metric('Fleiss kappa','0.128')
    st.write('Only 8 original samples are labeled sarcastic. 599 of 800 samples have annotator disagreement; all official labels match the strict majority vote.')
    st.subheader('Augmentation experiments')
    st.dataframe(pd.DataFrame({'Dataset':['V1','V2','V3'],'Non-sarcastic':[528]*3,'Ambiguous':[106,106,200],'Sarcastic':[6,200,200],'Synthetic additions':[0,194,288]}),hide_index=True,use_container_width=True)
    st.warning('Augmented examples are AI-generated; human verification is pending. The deployed model uses only original training data.')
elif page=='Evaluation':
    st.header('Model evaluation')
    rows=[('SarcasmLens V2',.522742,.8125),('mBERT Fusion V3',.492070,.775),('Jayden Run 1',.444767,.8625),('Jayden Run 2',.439576,.85625),('Jayden Run 3',.397362,.8125),('Abdulhakim Run 1',.396994,.75),('Phase 2a TF-IDF LR',.394887,.76875),('Belhassen Run 3',.390668,.75),('ChatGPT zero-shot',.364237,.6625),('Belhassen Run 1',.318834,.80625),('Majority baseline',.301370,.825)]
    df=pd.DataFrame(rows,columns=['Model','Macro-F1','Accuracy'])
    st.caption('Full 160-sample test set. Competition runs are reproductions, not recovered original submissions. V2 and V3 results are retrospective.')
    chart(df,'Model','Macro-F1',range_y=[0,1]); st.dataframe(df,hide_index=True,use_container_width=True)
    st.subheader('Per-class performance — SarcasmLens V2')
    chart(pd.DataFrame({'Class':LABELS,'F1':[.896797,.171429,.5]}),'Class','F1',color='Class',color_discrete_sequence=COLORS,range_y=[0,1])
    st.dataframe(pd.DataFrame({'Class':LABELS,'Test support':[132,26,2],'Correct':[126,3,1],'Recall':[126/132,3/26,1/2]}),hide_index=True,use_container_width=True)
    st.warning('Only two sarcastic test samples; ambiguous recall is 11.54%. Independent evaluation is needed.')
    st.subheader('Annotation disagreement and common mistakes')
    st.write('Among six reproduced competition runs, 22 samples were missed by at least four models and 15 by all six. Of the 22 common mistakes, 17 had human annotation disagreement. This association is exploratory, not causal.')
elif page=='Model Comparison':
    st.header('Model comparison and deployment selection')
    st.caption('V2 is the only live model. Transformer results below are recorded experimental metrics.')
    df=pd.DataFrame({'Criterion':['Grouped CV Macro-F1','Full test Macro-F1','Test accuracy','Ambiguous F1','Sarcastic F1','Mean CPU latency (ms)','P95 CPU latency (ms)','Artifact size (MiB)','Peak process RSS (MiB)'],'V2 Hybrid LR':[.453577,.522742,.8125,.171429,.5,3.635063,5.22692,2.343633,194.121],'V3 mBERT Fusion':[.470240,.492070,.775,.102564,.5,149.125129,190.917115,683.635214,1480.8008]})
    st.dataframe(df,hide_index=True,use_container_width=True)
    chart(pd.DataFrame({'Model':['V2 Hybrid LR','V3 mBERT Fusion'],'Mean CPU latency (ms)':[3.635063,149.125129]}),'Model','Mean CPU latency (ms)')
    st.subheader('Fine-tuning experiments')
    st.dataframe(pd.DataFrame({'Training variant':['Original','Sarcasm augmented','Sarcasm + ambiguity augmented'],'mBERT CV Macro-F1':[.365523,.363633,.326070],'XLM-R CV Macro-F1':[.356429,.317942,.301364]}),hide_index=True,use_container_width=True)
    st.write('Standalone fine-tuned classifiers achieved zero sarcastic F1 in grouped CV. Fixed-five-epoch mBERT feature fusion improved grouped CV Macro-F1 to 0.470240.')
    st.subheader('Final deployment comparison')
    st.dataframe(pd.DataFrame({'Candidate':['V2','V2 adjusted','V3','V3 adjusted'],'Historical Macro-F1':[.522742,.513787,.492070,.335415],'Accuracy':[.8125,.7375,.775,.70625],'CPU mean ms':[3.710581,3.715871,158.023826,158.029634],'Illustrative matches (of 60)':[2,4,4,6]}),hide_index=True,use_container_width=True)
    st.write('Nested CV: adjusted mBERT fusion 0.503572; tuned ensemble 0.494975. Exploratory Hybrid LR + Qwen context fusion 0.508039, versus fixed adjusted Hybrid LR 0.504624. The small gain does not justify the hosting cost. Qwen six-shot standalone CV Macro-F1 was 0.281942.')
    st.success('Selected for deployment: V2 Hybrid LR. Higher observed test Macro-F1, approximately 41 times faster CPU inference and 292 times smaller artifact than V3.')
    st.warning('V3 leads grouped CV. V2 selection is retrospective, not proof of superior independent generalization. Both models use original training data only.')
    st.caption('Controlled local CPU benchmark: one thread, 100 original training inputs, three repeats after warm-up. Formal hosted latency benchmark is pending; preliminary hosted measurements are not comparable to this controlled CPU benchmark.')
else:
    st.header('About SarcasmLens')
    st.write('ARI 510 research project — Chaima Zaghouani, University of Michigan–Flint.')
    st.markdown('**Method:** Parent and reply word/character TF-IDF, 26 heuristic linguistic features, weighted fusion and class-weighted Logistic Regression. CPU inference; no paid API.')
    st.markdown('**Credits:** Jayden Farrell’s reproduced competition approach informed the reply-only baseline. Other competition comparisons include Abdulhakim YM Abayu and Belhassen Khefacha. AI assistance was used for code development, synthetic augmentation, preliminary error review and documentation.')
    st.markdown('**Limitations:** Severe class imbalance, annotation disagreement, uncalibrated probabilities, heuristic bilingual cues, retrospective selection and no independent external evaluation. Intended for research demonstrations, not automated moderation decisions.')
    st.markdown('[Project repository](https://github.com/Chaima-Zaghouani/Detecting-Sarcasm-in-Code-Switched-Turkish-English-Fan-Discourse)')
    st.caption('Permission to display the selected historical conversation has been confirmed by the project author. Broader dataset and model redistribution permissions require separate verification.')
st.divider(); st.caption('SarcasmLens V2 • Research prototype • Local CPU inference')
