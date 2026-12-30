import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(page_title='FM2020 Player Similarity Finder', layout='wide')

attr_cols = [
    'Acc', 'Aer', 'Agg', 'Agi', 'Ant', 'Bal', 'Bra', 'Cmd', 'Cmp', 'Cnt',
    'Com', 'Cor', 'Cro', 'Dec', 'Det', 'Dri', 'Ecc', 'Fin', 'Fir', 'Fla',
    'Fre', 'Han', 'Hea', 'Jum', 'Kic', 'L Th', 'Ldr', 'Lon', 'Mar', 'Nat',
    'OtB', '1v1', 'Pac', 'Pas', 'Pen', 'Pos', 'Pun', 'Ref', 'Sta', 'Str',
    'Tck', 'Tea', 'Tec', 'Thr', 'TRO', 'Vis', 'Wor'
]

gk_attr = ['Aer', 'Cmd', 'Com', 'Ecc', 'Han', 'Kic', '1v1', 'Pun', 'Ref', 'TRO', 'Thr']
outfield_attr = [col for col in attr_cols if col not in gk_attr]
gk_attr = gk_attr + outfield_attr


@st.cache_data
def load_data(path):
    df = pd.read_csv(path)
    df['Search'] = df.index.astype(str) + ' - ' + df['Name'] + ', ' + df['Club']

    gk_mask = df['Position'] == 'GK'
    gk_indices = df.index[gk_mask].to_numpy()
    outfield_indices = df.index[~gk_mask].to_numpy()

    outfield_scaled = MinMaxScaler().fit_transform(df.loc[~gk_mask, outfield_attr])
    gk_scaled = MinMaxScaler().fit_transform(df.loc[gk_mask, gk_attr])

    return df, outfield_scaled, gk_scaled, outfield_indices, gk_indices


@st.cache_resource
def train_models(outfield_scaled, gk_scaled):
    outfield_finder = NearestNeighbors(metric='cosine').fit(outfield_scaled)
    gk_finder = NearestNeighbors(metric='cosine').fit(gk_scaled)
    return outfield_finder, gk_finder


def find_players(df, outfield_scaled, gk_scaled, outfield_indices, gk_indices, outfield_finder, gk_finder, index, max_age=45, max_value=200_000_000, max_wage=1_000_000):
    if df.loc[index, 'Position'] == 'GK':
        pos = int(pd.Index(gk_indices).get_loc(index))
        distances, indices = gk_finder.kneighbors(gk_scaled[pos].reshape(1, -1), n_neighbors=500)
        matched_indices = gk_indices[indices[0]]
    else:
        pos = int(pd.Index(outfield_indices).get_loc(index))
        distances, indices = outfield_finder.kneighbors(outfield_scaled[pos].reshape(1, -1), n_neighbors=500)
        matched_indices = outfield_indices[indices[0]]

    similars = df.loc[matched_indices].copy()
    similars['Similarity'] = 1 - distances[0]

    mask = (
        (similars['Age'] <= max_age)
        & (similars['Value'] <= max_value)
        & (similars['Wage'] <= max_wage)
        & (similars.index != index)
    )
    filtered = similars[mask]

    return filtered.head(10)[
        ['Name', 'Age', 'Position', 'Club', 'Value', 'Wage', 'Expires', 'Min Fee Rls', 'Personality', 'Similarity']
    ]


def radars(df, player_id, compare_id, attributes):
    player_data = df.loc[player_id]
    compare_data = df.loc[compare_id]

    player_name = player_data['Name']
    compare_name = compare_data['Name']

    figure = go.Figure()

    figure.add_trace(go.Scatterpolar(
        r=[player_data[a] for a in attributes],
        theta=attributes,
        fill='toself',
        name=player_name
    ))

    figure.add_trace(go.Scatterpolar(
        r=[compare_data[a] for a in attributes],
        theta=attributes,
        fill='toself',
        name=compare_name
    ))

    figure.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 20])),
        showlegend=True,
        title=f'Comparison: {player_name} vs {compare_name}',
    )

    return figure


@st.fragment
def display(df, results, selected_index):
    st.subheader(f'Players similar to {df.loc[selected_index, "Name"]}')
    st.write('Click a row to see attribute comparison')

    event = st.dataframe(
        data=results.style.format({'Similarity': '{:.2%}', 'Value': '£{:,}', 'Wage': '£{:,}'}),
        hide_index=True,
        on_select='rerun',
        selection_mode='single-row'
    )

    if len(event.selection.rows) > 0:
        compare_id = results.index[event.selection.rows[0]]
        chart_attrs = gk_attr if df.loc[selected_index, 'Position'] == 'GK' else outfield_attr

        st.subheader('Attribute Comparison')
        fig = radars(df, selected_index, compare_id, chart_attrs)
        st.plotly_chart(fig, width='stretch', height=600)

        show_cols = [
            'Name', 'Age', 'Height', 'Weight', 'Personality', 'Position',
            'Club', 'Division', 'Value', 'Wage', 'Expires', 'Min Fee Rls'
        ] + attr_cols
        st.dataframe(
            data=df.loc[[selected_index, compare_id], show_cols].style.format({'Value': '£{:,}', 'Wage': '£{:,}'}),
            hide_index=True
        )
    else:
        st.subheader('Attribute Comparison')
        st.write('Select a player from the table to see the attribute spread')


if 'active_index' not in st.session_state:
    st.session_state.active_index = None


def clear_active_search():
    st.session_state.active_index = None


df, outfield_scaled, gk_scaled, outfield_indices, gk_indices = load_data('fm2020_players_june_2019.csv')
outfield_finder, gk_finder = train_models(outfield_scaled, gk_scaled)

st.title('FM2020 Player Similarity Finder')
st.write('Find similar players based on their attribute spread')

st.sidebar.header('Search Settings')

search_query = st.sidebar.text_input('Search for a player or club', on_change=clear_active_search).strip()
player_map = {}

if search_query:
    matches = df[df['Name'].str.contains(search_query, case=False, regex=False, na=False) | df['Club'].str.contains(search_query, case=False, regex=False, na=False)].head(100)
    player_map = dict(zip(matches['Search'], matches.index))

selected_player_name = st.sidebar.selectbox('Select a Player', options=list(player_map.keys()), index=None, on_change=clear_active_search)
selected_index = player_map[selected_player_name] if selected_player_name is not None else None

search = st.sidebar.button('Find Similar Players')

if selected_index is not None:
    summary_cols = ['Name', 'Age', 'Position', 'Club', 'Value', 'Wage', 'Expires', 'Min Fee Rls', 'Personality']
    st.subheader('Selected Player')
    st.dataframe(
        data=df.loc[[selected_index], summary_cols].style.format({'Value': '£{:,}', 'Wage': '£{:,}'}),
        hide_index=True,
    )

if search:
    if selected_index is not None:
        st.session_state.active_index = selected_index
    else:
        st.sidebar.error('Select a player from the dropdown')

if st.session_state.active_index is not None:
    age = st.sidebar.slider('Max Age', min_value=16, max_value=45, value=45)
    wage = st.sidebar.select_slider(
        'Max Weekly Wage (£)',
        options=[0, 500, 1000, 2000, 5000, 10000, 25000, 50000, 100000, 250000, 500000, 1000000],
        value=1000000,
        format_func=lambda x: f'£{x:,}'
    )
    value = st.sidebar.select_slider(
        'Max Value (£)',
        options=[0, 10000, 50000, 100000, 500000, 1000000, 5000000, 10000000, 25000000, 50000000, 100000000, 200000000],
        value=200000000,
        format_func=lambda x: f'£{x:,}'
    )

    with st.spinner('Calculating...'):
        results = find_players(
            df, outfield_scaled, gk_scaled, outfield_indices, gk_indices, outfield_finder, gk_finder,
            st.session_state.active_index, age, value, wage
        )
        if not results.empty:
            display(df, results, st.session_state.active_index)
        else:
            st.warning('No players found matching filters')
