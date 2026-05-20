import streamlit as st
import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Page setup
# -----------------------------

st.set_page_config(
    page_title="Provenance AI",
    page_icon="🎨",
    layout="wide"
)

st.title("🎨 Provenance AI")
st.markdown(
    """
    **An AI art-history assistant for exploring artists, movements, styles, and hidden creative connections.**
    
    Ask a question about artistic influence, symbolism, abstraction, movements, or stylistic relationships.
    """
)


# -----------------------------
# Custom styling
# -----------------------------

st.markdown("""
<style>

/* Main app background */
.stApp {
    background: linear-gradient(
        135deg,
        #0E1117 0%,
        #111827 40%,
        #1B263B 100%
    );
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #1A1F2B;
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Title styling */
h1 {
    color: #FAF7F2 !important;
    font-size: 3.2rem !important;
    letter-spacing: -1px;
}

/* Accent colors */
strong {
    color: #FF70A6;
}

/* Buttons */
.stButton button {
    background-color: #2A9D8F;
    color: white;
    border-radius: 12px;
    border: none;
    font-weight: 600;
    padding: 0.6rem 1.2rem;
    transition: 0.3s;
}

.stButton button:hover {
    background-color: #23867A;
    transform: translateY(-2px);
}

/* Text input */
textarea {
    border-radius: 14px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
}

/* Answer box */
[data-testid="stMarkdownContainer"] {
    line-height: 1.7;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------
# Load artifacts
# -----------------------------

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_data
def load_data():
    rag_df = pd.read_csv("data/processed/rag_artist_profiles.csv")
    document_embeddings = np.load("data/embeddings/artist_profile_embeddings.npy")

    visual_df = pd.read_csv("data/processed/met_visual_artworks.csv")
    image_embeddings = np.load("data/embeddings/met_image_embeddings.npy")

    network_nodes_df = pd.read_csv("data/processed/artist_network_nodes.csv")
    network_edges_df = pd.read_csv("data/processed/artist_network_edges.csv")

    return (
        rag_df,
        document_embeddings,
        visual_df,
        image_embeddings,
        network_nodes_df,
        network_edges_df
    )

embedding_model = load_embedding_model()
(
    rag_df,
    document_embeddings,
    visual_df,
    image_embeddings,
    network_nodes_df,
    network_edges_df
) = load_data()


# -----------------------------
# Core RAG functions
# -----------------------------

def retrieve_similar_artists(query, top_k=5):
    query_embedding = embedding_model.encode([query])

    similarities = cosine_similarity(
        query_embedding,
        document_embeddings
    )[0]

    top_indices = similarities.argsort()[::-1][:top_k]

    results = rag_df.iloc[top_indices].copy()
    results["similarity_score"] = similarities[top_indices]

    return results[["artist", "similarity_score", "semantic_profile"]]


def build_rag_context(retrieved_df, max_chars_per_profile=1200):
    context_blocks = []

    for _, row in retrieved_df.iterrows():
        profile = str(row["semantic_profile"])[:max_chars_per_profile]

        block = f"""
Source {len(context_blocks) + 1}
Artist: {row['artist']}
Similarity Score: {row['similarity_score']:.4f}
Profile:
{profile}
"""
        context_blocks.append(block.strip())

    return "\n\n---\n\n".join(context_blocks)


def build_rag_prompt(user_query, rag_context):
    return f"""
You are Provenance, an AI art-history research assistant.

Answer the user's question using ONLY the retrieved artist profiles provided below.

If the retrieved context is incomplete, say so clearly. Do not invent facts.

=====================
RETRIEVED CONTEXT
=====================

{rag_context}

=====================
USER QUESTION
=====================

{user_query}

=====================
INSTRUCTIONS
=====================

- Give a clear, thoughtful answer.
- Explain connections between artists, styles, movements, influences, and themes.
- Mention uncertainty when the evidence is limited.
- Keep the answer grounded in the retrieved profiles.

ANSWER:
"""


def ask_provenance(user_query, top_k=5, model="gpt-4.1-mini"):
    retrieved_artists = retrieve_similar_artists(user_query, top_k=top_k)

    rag_context = build_rag_context(retrieved_artists)

    rag_prompt = build_rag_prompt(user_query, rag_context)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": rag_prompt
            }
        ],
        temperature=0.3,
        max_tokens=700
    )

    answer = response.choices[0].message.content

    return answer, retrieved_artists

def find_similar_artworks(query_index, top_k=5):
    query_embedding = image_embeddings[query_index].reshape(1, -1)

    similarities = cosine_similarity(
        query_embedding,
        image_embeddings
    )[0]

    similarities[query_index] = -1

    top_indices = similarities.argsort()[::-1][:top_k]

    results = visual_df.iloc[top_indices].copy()
    results["visual_similarity_score"] = similarities[top_indices]

    return results


# -----------------------------
# User interface
# -----------------------------

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Number of source artists", min_value=3, max_value=10, value=5)
    model = st.text_input("OpenAI model", value="gpt-4.1-mini")

    st.markdown("---")
    st.caption("Powered by OpenAI and semantic retrieval.")


query = st.text_area(
    "Ask Provenance a question:",
    placeholder="Example: Which artists connect abstraction with spirituality, symbolism, or dreamlike themes?",
    height=100
)

ask_button = st.button("Ask Provenance ✨")

if ask_button:
    if not query.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Searching artistic connections..."):
            answer, sources = ask_provenance(query, top_k=top_k, model=model)

        st.subheader("Answer")
        st.write(answer)

        st.subheader("Retrieved Source Artists")
        st.dataframe(
            sources[["artist", "similarity_score"]],
            use_container_width=True
        )

        with st.expander("View retrieved artist profiles"):
            for _, row in sources.iterrows():
                st.markdown(f"### {row['artist']}")
                st.markdown(f"**Similarity score:** {row['similarity_score']:.4f}")
                st.write(row["semantic_profile"])

st.divider()
    
st.subheader("Visual Similarity Explorer")

st.markdown(
    "Select an artwork from the Met image sample and discover visually similar works using CLIP image embeddings."
)

artwork_options = visual_df.apply(
    lambda row: f"{row['title']} — {row['artistDisplayName']}",
    axis=1
).tolist()

selected_artwork = st.selectbox(
    "Choose an artwork:",
    artwork_options
)

selected_index = artwork_options.index(selected_artwork)

query_artwork = visual_df.iloc[selected_index]

st.markdown("### Query Artwork")
st.image(
    query_artwork["primaryImageSmall"],
    caption=f"{query_artwork['title']} — {query_artwork['artistDisplayName']}",
    width=350
)

if st.button("Find Visually Similar Artworks ✨"):
    similar_artworks = find_similar_artworks(selected_index, top_k=5)

    st.markdown("### Similar Artworks")

    cols = st.columns(5)

    for col, (_, row) in zip(cols, similar_artworks.iterrows()):
        with col:
            st.image(row["primaryImageSmall"], width=180)
            st.markdown(f"**{row['title']}**")
            st.caption(row["artistDisplayName"])
            st.caption(f"Similarity: {row['visual_similarity_score']:.4f}")

st.divider()

st.subheader("Artist Connection Explorer")

st.markdown(
    "Choose an artist to discover other artists whose profiles are most closely connected through shared styles, movements, places, influences, and historical context."
)

selected_artist = st.selectbox(
    "Choose an artist to explore:",
    network_nodes_df["artist"].sort_values().unique()
)

selected_node = network_nodes_df[
    network_nodes_df["artist"] == selected_artist
].iloc[0]

st.markdown(f"### {selected_artist}")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Artist Group", int(selected_node["community"]))

with col2:
    st.metric("Connections", int(selected_node["degree"]))

with col3:
    st.metric("Network Influence", round(selected_node["degree_centrality"], 3))

related_edges = network_edges_df[
    (network_edges_df["source_artist"] == selected_artist) |
    (network_edges_df["target_artist"] == selected_artist)
].copy()

related_edges["related_artist"] = related_edges.apply(
    lambda row: row["target_artist"]
    if row["source_artist"] == selected_artist
    else row["source_artist"],
    axis=1
)

related_edges = related_edges.sort_values(
    "similarity_score",
    ascending=False
)

st.markdown("### Most Closely Related Artists")
st.caption(
    "Higher scores indicate stronger similarity in artistic themes, styles, movements, and conceptual descriptions."
)

closest_table = related_edges[
    ["related_artist", "similarity_score"]
].head(10).copy()

closest_table["similarity_score"] = (
    closest_table["similarity_score"].round(4)
)

closest_table.columns = [
    "Similar Artist",
    "Similarity Score"
]

st.markdown(
    closest_table.to_html(index=False, justify="left"),
    unsafe_allow_html=True
)

st.markdown("### Artistic Community")

st.caption(
    "Artists portraying similar artistic themes, styles, and/or conceptual patterns are grouped into the same communities."
)

st.caption(
    "**Connections** = number of strong artist relationships in the community | "
    "**Network Influence** = how central the artist is within this community"
)

same_community = network_nodes_df[
    network_nodes_df["community"] == selected_node["community"]
].sort_values("degree_centrality", ascending=False)

community_table = same_community[
    ["artist", "degree", "degree_centrality"]
].head(15).copy()

community_table["degree_centrality"] = (
    community_table["degree_centrality"].round(4)
)

community_table.columns = [
    "Artist",
    "Connections",
    "Network Influence"
]

st.markdown(
    community_table.to_html(index=False, justify="left"),
    unsafe_allow_html=True
)