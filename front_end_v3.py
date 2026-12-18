"""Graph Explorer - Streamlit front end."""
from __future__ import annotations
import math
import copy
import html
import re
from pathlib import Path
from urllib.parse import quote
from network_build import assign_super_clusters
import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_agraph import agraph
from wordcloud import WordCloud
#from summary_gen import summarize
from graph_layout import BIN_STYLE, build_graph
from network_build import build_network
from plots import plot_cluster_timeline, plot_landmark_timeline

#something
DEBUG_DUMP_CSV = False  # write the dataframes returned by build_network to disk
DATA_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="VA Study Explorer",
    page_icon="va.ico",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
button[kind="tertiary"],
button[data-testid="stBaseButton-tertiary"] {
    color: #FFFFFF !important;
}
button[kind="tertiary"] p,
button[data-testid="stBaseButton-tertiary"] p,
button[kind="tertiary"]:hover,
button[data-testid="stBaseButton-tertiary"]:hover,
button[kind="tertiary"]:focus,
button[data-testid="stBaseButton-tertiary"]:focus {
    color: #FFFFFF !important;
}
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #161b27; border-right: 1px solid #252d3d; }
[data-testid="stSidebar"] * { color: #c8d0e0 !important; }
.block-container { padding: 1.5rem 2rem !important; max-width: 100% !important; }

.graph-header { display: flex; align-items: baseline; gap: 12px; margin-bottom: 1.25rem; }
.graph-title  { font-size: 1.15rem; font-weight: 600; color: #e2e8f0; letter-spacing: -0.01em; margin: 0; }
.graph-subtitle { font-size: 0.78rem; color: #556070; font-family: 'SF Mono', 'Fira Code', monospace; }

[data-testid="stExpander"] { background: #161b27; border: 1px solid #252d3d; }
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p { color: #000000 !important; }
[data-testid="stExpander"] summary svg { color: #000000 !important; }
[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] summary:hover p,
[data-testid="stExpander"] summary:hover svg { color: #ffffff !important; }
[data-testid="stExpander"] summary[aria-expanded="false"]:not(:hover),
[data-testid="stExpander"] summary[aria-expanded="false"]:not(:hover) p,
[data-testid="stExpander"] summary[aria-expanded="false"]:not(:hover) svg { color: #ffffff !important; }
[class*="st-key-expander_help_"] button {
    width: 2rem;
    min-width: 2rem;
    height: 2rem;
    min-height: 2rem;
    padding: 0;
    border: 1px solid #ffffff;
    border-radius: 50%;
    background-color: #2563eb;
}
[class*="st-key-expander_help_"] button,
[class*="st-key-expander_help_"] button * {
    color: #ffffff !important;
}
[class*="st-key-expander_help_"] button:hover {
    background-color: #1d4ed8;
}
[class*="st-key-expander_help_"] button:hover,
[class*="st-key-expander_help_"] button:hover * {
    color: #ffffff !important;
}

.stMarkdown ul li, .stMarkdown ul li::marker { color: white !important; }
button, button * { color: #000000 !important; }
[data-testid="stSidebar"] button, [data-testid="stSidebar"] button * {
    color: #000000 !important;
}
button:hover, button:hover *,
button:focus-visible, button:focus-visible *,
button:active, button:active * { color: #ffffff !important; }
.st-key-cluster_timeline_years [data-testid="stSlider"] * { color: #ffffff !important; }
.st-key-cluster_timeline_years [data-testid="stSlider"] [role="slider"] {
    background-color: #ffffff !important;
}
.st-key-graph_zoom_view [data-testid="stWidgetLabel"],
.st-key-graph_zoom_view [data-testid="stWidgetLabel"] * {
    color: #ffffff !important;
}
</style>
""",
    unsafe_allow_html=True,
)


# ── Small UI helpers ─────────────────────────────────────────────────────────
def heading(text: str, level: int = 1) -> None:
    st.markdown(
        f"<h{level} style='text-align:center; color:white;'>{text}</h{level}>",
        unsafe_allow_html=True,
    )


def white_text(text: str) -> None:
    st.markdown(f'<span style="color:white">{text}</span>', unsafe_allow_html=True)




def handle_selection():

    # Access the selection data using the chart's key
    if st.session_state["cluster_timeline"]:
        selection_data = st.session_state["cluster_timeline"]["selection"]
        pt = str(selection_data['points'][0]['customdata'][0])
        node_id = pt.replace("<br>"," ")
        if (node_id != st.session_state.clicked_node_id) and (node_id != st.session_state.non_va_node):
            #st.session_state.clicked_node_id = str(clicked)
            st.session_state.masked_nodes = {}
            if 'non_va' not in node_id:
                st.session_state.non_va = False
                st.session_state.non_va_node = None
                st.session_state.clicked_node_id = node_id
            else:
                st.session_state.non_va_node = node_id
            st.rerun(scope="fragment")
        if (node_id == st.session_state.clicked_node_id)and (st.session_state.non_va_node is not None):
            st.session_state.non_va_node = None
            st.rerun(scope="fragment")


     

def show_figure(fig) -> None:
    """Render Plotly or Matplotlib figures and release Matplotlib resources."""
    if fig is None:
        st.info("Not enough dated studies to draw this figure.")
        return
    if isinstance(fig, go.FigureWidget):
        st.plotly_chart(fig,
                        key="cluster_timeline",
                        on_select=handle_selection,
                        selection_mode="points"
                         )
    else:
        st.pyplot(fig)
        plt.close(fig)


# ── State ────────────────────────────────────────────────────────────────────
STATE_DEFAULTS = {
    "studies": None,
    "df_edges": None,
    "nodes": [],
    "edges": [],
    "graph_config": None,
    "authors": [],
    "term": "",
    "breakthrough_descriptions": [],
    "processing": False,
    "clicked_node_id": None,
    "masked_nodes": {}, 
    "cluster_timeline":None,
    'new_click': False,
    "cluster_timeline_text_expand": False,
    "graph_text_expand": False,
    "author_text_expand": False,
    "sidebar_text_expand": False,
    "landmark_timeline_text_expand": False,
    "non_va":False,
    "non_va_node": None

}

for key, default in STATE_DEFAULTS.items():
    st.session_state.setdefault(key, default)


@st.cache_data(ttl="1h", max_entries=32, show_spinner=False)
def _load_search_data(query: str, _progress_callback=None):
    if query.strip().casefold() == "test":
        df_studies = pd.read_csv(DATA_DIR / "test_df_studies.csv")
        df_network = pd.read_csv(DATA_DIR / "test_df_network.csv")
        df_edges = pd.read_csv(DATA_DIR / "test_df_edges.csv")
        df_nodes = pd.read_csv(DATA_DIR / "test_df_nodes.csv")
        authors_path = DATA_DIR / "test_df_authors.csv"
        authors = (
            pd.read_csv(authors_path)["Author"].dropna().astype(str).tolist()
            if authors_path.exists()
            else []
        )
        breakthrough_descriptions_path = DATA_DIR / "test_df_breakthrough_descriptions.csv"
        breakthrough_descriptions = (
            pd.read_csv(breakthrough_descriptions_path)["Breakthrough_Description"].dropna().astype(str).tolist()
            if breakthrough_descriptions_path.exists()
            else []
        )

        return df_studies, df_network, df_edges, df_nodes, authors, breakthrough_descriptions

    return build_network(query, progress_callback=_progress_callback)


def run_search(query: str, progress_callback=None) -> None:
    df_studies, df_network, df_edges, df_nodes, authors, breakthrough_descriptions = _load_search_data(
        query, _progress_callback=progress_callback
    )
    if len(df_studies) == 0:
        st.session_state.update(
        studies=None,
        df_edges=None,
        nodes=[],
        edges=[],
        graph_config=None,
        authors=[],
        breakthrough_descriptions=[],
        masked_nodes={},
        processing=True,
        )
    else:

        if DEBUG_DUMP_CSV:
            
            for name, df in [("studies", df_studies), ("network", df_network),
                            ("edges", df_edges), ("nodes", df_nodes)]:
                df.to_csv(DATA_DIR / f"test_df_{name}.csv", index=False)
            
            pd.Series(authors, name="Author").to_csv(
                DATA_DIR / "test_df_authors.csv", index=False
            )

            pd.Series(breakthrough_descriptions, name="Breakthrough_Description").to_csv(
                DATA_DIR / "test_df_breakthrough_descriptions.csv", index=False
            )

        if progress_callback is not None:
            progress_callback("Step 7 of 7: Assembling the interactive cluster graph.")
        nodes, edges, config = build_graph(df_nodes, df_edges)
        st.session_state.update(
            studies=df_studies,
            df_edges=df_edges,
            nodes=nodes,
            edges=edges,
            graph_config=config,
            authors=authors,
            breakthrough_descriptions=breakthrough_descriptions
        )


# ── Header + search ──────────────────────────────────────────────────────────
has_results = st.session_state.studies is not None


def start_process():
    term = st.session_state.term.strip()
    if not term:
        return

    st.session_state.update(
        studies=None,
        df_edges=None,
        nodes=[],
        edges=[],
        graph_config=None,
        authors=[],
        breakthrough_descriptions=[],
        masked_nodes={},
        processing=True,
    )
        

with st.form("search_form", border=False):  # form => pressing Enter also submits
    search_query = st.text_input("Search", placeholder="Search for a treatment or drug.", key="term")
    submitted = st.form_submit_button("Submit",
                                       disabled=st.session_state.processing,
                                         on_click=start_process
    )


if st.session_state.processing:
    search_status = st.empty()
    search_steps = []

    def update_search_status(message: str) -> None:
        search_steps.append(message)
        search_status.markdown("\n\n".join(f"- {step}" for step in search_steps))

    try:
        run_search(search_query.strip(), progress_callback=update_search_status)
    finally:
    
        search_status.empty()
        st.session_state.processing = False

    st.rerun()
    

# ── Sections ─────────────────────────────────────────────────────────────────
def render_landmark_timelines(studies) -> None:
    with st.expander("Landmark paper timelines", expanded=True):

        @st.fragment
        def expandable_text_landmark_timeline():
            txt = """
               For each of the respective study types we have created a timeline of landmark papers below.
               These are VA primary papers (returned from the initial query) that have the highest number of
               citations. They are placed along the timeline based on their year of publication. Below the
               timeline figure, the studies are under a subheading of their resprective AI generated breakthrough along
               with a brief synopsis of their conclusions and a link to the pubmed listing for the paper. 
            """
            # Display either full text or truncated preview
            if st.session_state.landmark_timeline_text_expand:
                white_text(txt)
                btn_label = "Show less"
            else:
                white_text("For each of the respective study types we have created a timeline of landmark papers below...")
                btn_label = "Show more"

            # Style the button to look like a clean, borderless text link
            if st.button(btn_label, type="tertiary", key="landmark_timeline_text_btn"):
                if st.session_state.landmark_timeline_text_expand:
                    st.session_state.landmark_timeline_text_expand = False
                else:
                    st.session_state.landmark_timeline_text_expand = True
                st.rerun(scope="fragment")  # Reruns ONLY this fragment

        expandable_text_landmark_timeline()



        for bin_name in studies["Bin"].unique():
            if bin_name == 'non_va':
                continue
            df_bin = studies[(studies["Bin"] == bin_name) & (studies["Degree"] == 1)].copy()
            df_bin = df_bin.drop_duplicates(subset=["Abstract"]).copy()
            df_bin.sort_values(by="Strength", inplace=True, ascending=False)
            df_bin.to_csv('timeline_test.csv', index=False)            
            df_top = df_bin.head(10)

            heading(f"{bin_name.capitalize()} Landmark VA Papers Timeline")
            show_figure(plot_landmark_timeline(df_top))

            heading("Key Findings", 2)
            for btc in df_top.BreakthruCluster.unique():

                sub_head = re.sub(r"(?is)<citations>.*?(?:<citations/>|</citations>)", "", btc)
                sub_head = re.sub(r"\s+", " ", sub_head)
                sub_head = sub_head.strip()

                heading(sub_head, 3)
                cluster_df = df_top[df_top.BreakthruCluster == btc]
                findings = (
                    cluster_df.sort_values(by="Strength", ascending=False)
                    .dropna(subset=["Title", "Abstract", "ID", "Years"])
                    .head(5)
                    .copy()
                )

                for _, row in findings.iterrows():
                    text = str(row.get("Abstract", "")).strip()
                    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
                    excerpt = " ".join(sentences[-3:]) if len(sentences) >= 3 else " ".join(sentences)
                    if not excerpt:
                        continue

                    study_id = str(row.get("ID", "")).strip().removesuffix(".0")
                    pubmed_url = f"https://pubmed.ncbi.nlm.nih.gov/{quote(study_id, safe='')}/"
                    title = html.escape(str(row.get("Title", "")).strip())
                    year = str(row.get("Years", "")).strip()

                    st.markdown(
                        f'<p style="color:white; margin-bottom:0.5rem;">'
                        f'{html.escape(excerpt)}</p>'
                        f'<a href="{pubmed_url}" style="color: white;" target="_blank" rel="noopener noreferrer">'
                        f'{title} ({year})</a><br><br><br>',
                        unsafe_allow_html=True,
                    )

@st.fragment(key="cluster_timeline")
def render_cluster_timelines(studies, df_edges) -> None:
    clicked_node = st.session_state.clicked_node_id
    with st. expander("VA research timeline by cluster", expanded=True):
        heading("VA Research Timeline by Cluster")



        @st.fragment
        def expandable_text():
            txt = """
                Along the y-axis (right side) are AI-generated breakthroughs for the search term generated from
                review papers. For the VA studies returned from the query, each study is mapped to a 
                breakthrough using cosine similarity accross MeSH terms and titles. With KNN with TF-IDF to measure
                similarity, papers are clustered within both their respective breakthroughs and bin type (clinical, 
                human non-clinical, and animal). The clusters are mapped along the x-axis timeline based upon
                the median year of publication for the studies within the cluster. Lines linking the clusters
                are a measure of how many times papers in a source cluster were referenced by papers in a 
                target cluster. The relative counts are shown here as the thickness of the connecting lines.                 
                Click on a cluster to highlight highlight a cluster and  it's adjacent clusters and to get more
                information in the side bar with more exploration options.  Adjust the timeline at the top to
                focus in on a specifict time period. The clusters will only include studes within the selected
                timespan and their median studies along the timeline will relocate accordingly.     
            """
            # Display either full text or truncated preview
            if st.session_state.cluster_timeline_text_expand:
                white_text(txt)
                btn_label = "Show less"
            else:
                white_text(txt[:120])
                btn_label = "Show more"

            # Style the button to look like a clean, borderless text link
            if st.button(btn_label, type="tertiary", key="cluster_timeline_text_btn"):
                if st.session_state.cluster_timeline_text_expand:
                    st.session_state.cluster_timeline_text_expand = False
                else:
                    st.session_state.cluster_timeline_text_expand = True
                st.rerun(scope="fragment")  # Reruns ONLY this fragment

        
        expandable_text()

        studies['Years'] = studies['Years'].astype(int) 
        if st.session_state.non_va:
            studies = studies[(studies.VA_Afil==0) | (studies.Cluster==clicked_node)]
        else:
            studies = studies[studies.VA_Afil==1]
        # Select a range of float values
        values = st.slider(
            label="Select a range of Years:",
            min_value=int(studies.Years.min())-1,
             max_value= int(studies.Years.max()) + 1 ,
             value= (int(studies.Years.min())-1, int(studies.Years.max()) + 1),
             step= 1,
             key="cluster_timeline_years",
        )

        #Filter for selected timeline range
        rng_studies = studies[studies.Years.between(values[0], values[1])] 

        

        #Reassign the clusters
        #rng_studies['BreakthruCluster'] = assign_super_clusters(rng_studies, st.session_state['breakthrough_descriptions'])

        rng_clusters = rng_studies["Cluster"].astype(str).unique().tolist()
        rng_edges = df_edges[(df_edges.Source_cluster.isin(rng_clusters))&(df_edges.Target_cluster.isin(rng_clusters))]
        print(len(rng_edges))
        show_figure(
            plot_cluster_timeline(
                rng_studies,
                rng_edges,
                selected_cluster=clicked_node,
                masked_nodes=st.session_state.masked_nodes
            )
        )


def _connected_node_mask(clicked_node: str | None) -> set[str]:
    #connected = []
    e = st.session_state.df_edges.copy()
    e = e.nlargest(int(len(e) * .3), "count")


    def nav(node, connected=None):
        if connected is None:
            connected = {}
        connected[node] = list(e[e.Source_cluster==node]['Target_cluster'].values)
        cons = list(e[e.Source_cluster==node]['Target_cluster'].values)
        for c in cons:
            if c not in list(connected.keys()):
                nav(c, connected)
        #if len(cons)>0:
            #for c in cons:
             #   connected.extend(nav(c, connected))
        #else:
            #connected.append(node)

        return connected
            
        
    connected = nav(clicked_node)

    #connected = list(set(connected))


    st.session_state.masked_nodes = connected

@st.fragment()
def render_graph() -> str | None:
    studies = st.session_state.studies
    df_edges = st.session_state.df_edges

    clicked_node = st.session_state.clicked_node_id
    with st. expander("VA research timeline by cluster", expanded=True):
        heading("VA Research Timeline by Cluster")



        @st.fragment
        def expandable_text():
            txt = """
                Along the y-axis (right side) are AI-generated breakthroughs for the search term generated from
                review papers. For the VA studies returned from the query, each study is mapped to a 
                breakthrough using cosine similarity accross MeSH terms and titles. With KNN with TF-IDF to measure
                similarity, papers are clustered within both their respective breakthroughs and bin type (clinical, 
                human non-clinical, and animal). The clusters are mapped along the x-axis timeline based upon
                the median year of publication for the studies within the cluster. Lines linking the clusters
                are a measure of how many times papers in a source cluster were referenced by papers in a 
                target cluster. The relative counts are shown here as the thickness of the connecting lines.                 
                Click on a cluster to highlight highlight a cluster and  it's adjacent clusters and to get more
                information in the side bar with more exploration options.  Adjust the timeline at the top to
                focus in on a specifict time period. The clusters will only include studes within the selected
                timespan and their median studies along the timeline will relocate accordingly.     
            """
            # Display either full text or truncated preview
            if st.session_state.cluster_timeline_text_expand:
                white_text(txt)
                btn_label = "Show less"
            else:
                white_text("Along the y-axis (right side) are AI-generated breakthroughs for the search term generated from...")
                btn_label = "Show more"

            # Style the button to look like a clean, borderless text link
            if st.button(btn_label, type="tertiary", key="cluster_timeline_text_btn"):
                if st.session_state.cluster_timeline_text_expand:
                    st.session_state.cluster_timeline_text_expand = False
                else:
                    st.session_state.cluster_timeline_text_expand = True
                st.rerun(scope="fragment")  # Reruns ONLY this fragment

        
        expandable_text()

        studies['Years'] = studies['Years'].astype(int) 
        if st.session_state.non_va:
            studies = studies[(studies.VA_Afil==0) | (studies.Cluster==clicked_node)]
        else:
            studies = studies[studies.VA_Afil==1]
        # Select a range of float values
        values = st.slider(
            label="Select a range of Years:",
            min_value=int(studies.Years.min())-1,
             max_value= int(studies.Years.max()) + 1 ,
             value= (int(studies.Years.min())-1, int(studies.Years.max()) + 1),
             step= 1,
             key="cluster_timeline_years",
        )

        #Filter for selected timeline range
        rng_studies = studies[studies.Years.between(values[0], values[1])] 

        

        #Reassign the clusters
        #rng_studies['BreakthruCluster'] = assign_super_clusters(rng_studies, st.session_state['breakthrough_descriptions'])

        rng_clusters = rng_studies["Cluster"].astype(str).unique().tolist()
        rng_edges = df_edges[(df_edges.Source_cluster.isin(rng_clusters))&(df_edges.Target_cluster.isin(rng_clusters))]
       
        show_figure(
            plot_cluster_timeline(
                rng_studies,
                rng_edges,
                selected_cluster=clicked_node,
                masked_nodes=st.session_state.masked_nodes
            )
        )



    with st.expander("VA research graph", expanded=True):
        heading("VA Research Graph")

        @st.fragment
        def expandable_text_graph():
            txt = """
               Below is a citation newtork graph of VA studies. Each node is a cluster of studies
               grouped by their similarity to a breakthrough related to the search term (cosine similarity),
               their study type (clinical, human non-clinical, and animal), and their similarity to each other
               (KNN with TF-IDF). Arrow between the nodes illustrate the citation structure between the source 
               node and the target node where the studies in the target node cited studies in the source node. 
               The thickness of the line is a relative measure of the number of studies cited from the source node.
               Click on a cluster to highlight highlight a cluster and  it's adjacent clusters and to get more
               information in the side bar with more exploration options. Drag a cluster to rearrange the graph.
            """
            # Display either full text or truncated preview
            if st.session_state.graph_text_expand:
                white_text(txt)
                btn_label = "Show less"
            else:
                white_text("Below is a citation newtork graph of VA studies. Each node is a cluster of studies grouped...")
                btn_label = "Show more"

            # Style the button to look like a clean, borderless text link
            if st.button(btn_label, type="tertiary", key="cluster_text_btn"):
                if st.session_state.graph_text_expand:
                    st.session_state.graph_text_expand = False
                else:
                    st.session_state.graph_text_expand = True
                st.rerun(scope='fragment')  # Reruns ONLY this fragment

        expandable_text_graph()

        legend = " &nbsp;&nbsp;&nbsp; ".join(
            f"<span style='font-size:32px; color:{s['fill']};'>■</span> "
            f"<span style='color:white;'>{s['legend']}</span>"
            for s in BIN_STYLE.values()
        )
        st.markdown(
            f"<span style='color:white;'>**Legend:**</span> &nbsp;&nbsp;&nbsp; {legend}",
            unsafe_allow_html=True,
        )
        zoom_view = st.toggle(
            "Enable graph zoom",
            value=False,
            key="graph_zoom_view",
            help="Allow scrolling and double-clicking to zoom the graph.",
        )
        neighbors =[]
        #modify nodes list if clicked
        if st.session_state.clicked_node_id:
            #Track down the associated edges
            df_edges = st.session_state.df_edges.copy()
            e = df_edges.nlargest(int(len(df_edges) * .3), "count")
            neighbors = list(e[e["Source_cluster"] == str(st.session_state.clicked_node_id)]['Target_cluster'].values)
            
        



        with st.container(border=True, height=760, horizontal_alignment="center"):
            graph_config = st.session_state.graph_config
            graph_config = copy.deepcopy(graph_config)
            graph_config.width = "100%"
            graph_config.height = "740px"
            graph_config.interaction["zoomView"] = zoom_view

            nodes = list(copy.deepcopy(st.session_state.nodes))
            edges = list(copy.deepcopy(st.session_state.edges))

            
            if st.session_state.non_va:
                non_va_nodes = []
                for node in nodes:
                    if ("non_va" in node.id) or (node.id==st.session_state.clicked_node_id):
                        non_va_nodes.append(node)
                nodes = non_va_nodes
            else:
                va_nodes = []
                for node in nodes:
                    if 'non_va' not in node.id:
                        va_nodes.append(node)
                nodes = va_nodes

        

            if len(st.session_state.masked_nodes) > 0:
                masks = []
                masked_nodes = st.session_state.masked_nodes
                for v in list(masked_nodes.values()):
                    masks.extend(v)
                masks = list(set(masks + list(masked_nodes.keys())))

                for node in nodes:
                    #print(f"{node.id} {node.color['background']}")
                    if node.id in masks:
                        #node.color['background'] = "#8c1108"
                        node.color['border'] = "#01060c"
                        node.color['background'] = "rgba(0, 0, 0, 0)" 
                        node.opacity=1

                    if node.id==st.session_state.clicked_node_id:
                        #node.color['background'] = "#4a90d9"
                        node.color['border'] = "#000509"
                        node.color['background'] = "rgba(211, 211, 211, 1)" 
                        node.opacity=1  
                for edge in edges:
                    opac = .5                    
                    if edge.source in st.session_state.masked_nodes.keys():
                        #print(vars(edge))
                        if edge.to in st.session_state.masked_nodes[edge.source]:
                             opac = .8              
                    edge.color['opacity']=opac                   


            elif len(neighbors)>0:
                for node in nodes:
                    #print(f"{node.id} {node.color['background']}")
                    if node.id in neighbors:
                        #node.color['background'] = "#8c1108"
                        node.color['border'] = "#01060c"
                        node.opacity=1

                for edge in edges:  
                    if edge.source == st.session_state.clicked_node_id:                    
                        edge.color['opacity']=.8     

            if st.session_state.non_va:
                min_x = min(node.x - node.size for node in nodes)
                max_x = max(node.x + node.size for node in nodes)
                min_y = min(node.y - node.size for node in nodes)
                max_y = max(node.y + node.size for node in nodes)
                center_x = (min_x + max_x) / 2
                center_y = (min_y + max_y) / 2
                max_size = max(node.size for node in nodes)
                radius = ((max_size * 2 + 45) / (2 * math.sin(math.pi / (len(nodes)-1))))
                cnt = 0
                for node in nodes:
                    if node.id==st.session_state.clicked_node_id:
                        node.x = center_x
                        node.y = center_y
                    else:
                        angle = -math.pi / 2 + 2 * math.pi * cnt / (len(nodes)-1)
                        node.x = center_x + radius * math.cos(angle)
                        node.y = center_y + radius * math.sin(angle)
                        cnt+=1          
           
            for node in nodes:
                if node.id==st.session_state.clicked_node_id:
                    #node.color['background'] = "#4a90d9"
                    node.color['border'] = "#000509"
                    node.opacity=1 
            
            #new code
            clicked = agraph(
                nodes=nodes,
                edges=edges,
                config=graph_config,
            )   

        

            if clicked:
                if (str(clicked) != st.session_state.clicked_node_id) and (str(clicked) != st.session_state.non_va_node):
                    #st.session_state.clicked_node_id = str(clicked)
                    st.session_state.masked_nodes = {}
                    if 'non_va' not in str(clicked):
                        st.session_state.non_va = False
                        st.session_state.non_va_node = None
                        st.session_state.clicked_node_id = str(clicked)
                    else:
                        st.session_state.non_va_node = str(clicked)
                    st.rerun(scope="fragment")
                if (str(clicked) == st.session_state.clicked_node_id)and (st.session_state.non_va_node is not None):
                    st.session_state.non_va_node = None
                    st.rerun(scope="fragment")

            render_sidebar()



            #return agraph(
            #    nodes=nodes,
            #    edges=edges,
            #    config=graph_config,
            #)



def render_authors() -> None:
    with st.expander("Contributing VA researchers", expanded=True):
        authors = sorted(
            set(st.session_state.authors),
            key=lambda name: name.rsplit(maxsplit=1)[-1].casefold(),
        )
        heading("Contributing VA Researchers")

        @st.fragment
        def expandable_text_authors():
            txt = """
               Below is a list of all the VA researchers who contributed to the 
               studies shown above. A researcher has to be on the author list of a
               study and have a listed affiliation with the Department of Veterans
               Affairs. 
            """
            # Display either full text or truncated preview
            if st.session_state.author_text_expand:
                white_text(txt)
                btn_label = "Show less"
            else:
                white_text("Below is a list of all the VA researchers who contributed to the studies shown above...")
                btn_label = "Show more"

            # Style the button to look like a clean, borderless text link
            if st.button(btn_label, type="tertiary", key="author_text_btn"):
                if st.session_state.author_text_expand:
                    st.session_state.author_text_expand = False
                else:
                    st.session_state.author_text_expand = True
                st.rerun(scope="fragment")  # Reruns ONLY this fragment

        expandable_text_authors()


        heading(f"{len(authors)} VA researchers have worked toward advancing {st.session_state.term}", 3)
        heading(f"{len(st.session_state.studies)} studies were generated", 3)
                
        cols = st.columns(3)
        for i, name in enumerate(authors):
            cols[i % 3].markdown(f'<span style="color:white">{name}</span>', unsafe_allow_html=True)


def render_sidebar() -> None:
    if st.session_state.non_va_node:
        clicked_node = st.session_state.non_va_node
    else:
        clicked_node = st.session_state.clicked_node_id
    with st.sidebar:
        with st.expander("Cluster info", expanded=True):
            @st.fragment
            def expandable_sidebar_graph():
                txt = """
                Below is a list of the VA papers within the selected cluster. They are ordered 
                based on the year of publication. Click their link to go to their pubmed entries. 
                The primary VA papers are listed first. These are studies that were returned from the
                initial pubmed query. The secondary VA papers are listed next. These are the studies that
                were cited by the primary studies but did not appear within the initial query. 
                Click on the "Mask" button to highlight all of the studies downstream (i.e. recursivley mapping 
                the source target connections along the network) from the selected study.
                Click on the "Non-VA" studies to see how the selected VA cluster connects to the non-VA studies 
                returned from the query. 
                """
                # Display either full text or truncated preview
                if st.session_state.sidebar_text_expand:
                    white_text(txt)
                    btn_label = "Show less"
                else:
                    white_text("Below is a list of the VA papers within the selected cluster...")
                    btn_label = "Show more"

                # Style the button to look like a clean, borderless text link
                if st.button(btn_label, type="tertiary", key="sidebar_text_btn"):
                    if st.session_state.sidebar_text_expand:
                        st.session_state.sidebar_text_expand = False
                    else:
                        st.session_state.sidebar_text_expand = True
                    st.rerun(scope="fragment")  # Reruns ONLY this fragment

            expandable_sidebar_graph()


            if not clicked_node:
                st.caption("Click a node in the graph to see its studies.")
                return
            


            st.write(f"**Selected Node:** {clicked_node}")
            if 'non_va' not in clicked_node:
                col_mask, col_non_va = st.columns(2)
                with col_mask:
                    if len(st.session_state.masked_nodes)>0:
                        unmask_clicked = st.button("Unmask")
                        if unmask_clicked:
                            st.session_state.masked_nodes = {}
                            st.rerun(scope='fragment')
                    else:
                        mask_clicked = st.button("Mask")
                        if mask_clicked:
                            _connected_node_mask(clicked_node)
                            st.rerun(scope='fragment')     

                with col_non_va:
                    if st.session_state.non_va:
                        va_clicked = st.button("VA Studies")
                        if va_clicked:
                            st.session_state.non_va = False
                            st.rerun(scope='fragment')
                    else:
                        non_va_clicked = st.button("Non-VA Studies")
                        if non_va_clicked:
                            st.session_state.non_va = True
                            st.rerun(scope='fragment')  



            studies = st.session_state.studies
            selected_studies = studies[studies.Cluster==clicked_node]            
            if selected_studies.empty:
                return            
            selected_studies.sort_values(by="Years", inplace=True)
            titles = selected_studies["Title"].astype(str).tolist()
            cloud = WordCloud(width=800, height=400, background_color="white").generate(" ".join(titles))
            st.image(cloud.to_array())
            st.subheader("Primary Studies:")
            for i, (study_id, title, year) in enumerate(
                selected_studies[selected_studies.Degree==1][["ID", "Title", "Years"]].itertuples(index=False, name=None),
                start=1,
            ):
                study_id = str(int(study_id))
                url = f"https://pubmed.ncbi.nlm.nih.gov/{quote(study_id, safe='')}/"
                st.markdown(
                    f'<p>{i}. <a href="{url}" target="_blank" '
                    f'rel="noopener noreferrer">{html.escape(str(title) + "  (" + str(year)) + ")"}</a></p>',
                    unsafe_allow_html=True,
                )
            st.subheader("Secondary Studies:")
            for i, (study_id, title, year) in enumerate(
                selected_studies[selected_studies.Degree==2][["ID", "Title", "Years"]].itertuples(index=False, name=None),
                start=1,
            ):
                study_id = str(int(study_id))
                url = f"https://pubmed.ncbi.nlm.nih.gov/{quote(study_id, safe='')}/"
                st.markdown(
                    f'<p>{i}. <a href="{url}" target="_blank" '
                    f'rel="noopener noreferrer">{html.escape(str(title) + "  (" + str(year)) + ")"}</a></p>',
                    unsafe_allow_html=True,
                )


# ── Page body (only after a search has been run) ─────────────────────────────
clicked = None
#render_sidebar()
if has_results and not st.session_state.processing:

    studies = st.session_state.studies    
    st.download_button(
        label="Download studies CSV",
        data=studies.to_csv(index=False).encode("utf-8"),
        file_name="df_studies.csv",
        mime="text/csv",
    )
             

    cluster_timeline_slot = st.empty()
    network_graph_slot = st.empty()
    landmark_timeline_slot = st.empty()
    author_slot = st.empty()    
    with author_slot.container():
        render_authors()
    with landmark_timeline_slot.container():
        render_landmark_timelines(studies)
    with network_graph_slot.container():   
        render_graph()         
        #clicked = render_graph()
        #if clicked:
            #if (str(clicked) != st.session_state.clicked_node_id) and ('non_va' not in str(clicked)):
                #st.session_state.clicked_node_id = str(clicked)
                #st.session_state.masked_nodes = {}
                #st.session_state.non_va = False
                #st.rerun()
    #with cluster_timeline_slot.container():
        #tl_clicked = render_cluster_timelines(studies, st.session_state.df_edges)

    
    
