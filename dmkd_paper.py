# -*- coding: utf-8 -*-

# IMPORTS

# for analysis
import pandas as pd
import os
os.environ['USE_PYGEOS'] = '0'

import geopandas as gpd
import numpy as np
import math

# for plotly plotting
import plotly.io as pio
import plotly.offline as pyo
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from shapely.geometry import box

import timeit
from scipy.spatial.distance import pdist, squareform
from scipy.spatial import distance as scidist

import networkx as nx
import matplotlib.pyplot as plt
import networkx.algorithms.isomorphism as iso

from collections import Counter

from sklearn.mixture import GaussianMixture

# CONSTANTS THAT MUST BE SET BY USER

# folder where all data is saved
dirname = "C:\\Users\\megan\\Desktop\\PhD data\\hubs2017\\csv\\"

# OTHER CONSTANTS

# For Plotly plotting
pio.renderers.default = "browser"
pyo.offline.init_notebook_mode()

# Colour palette. Change here as necessary.
mycolors_discrete = [
    "#1b9e77",
    "#d95f02",
    "#7570b3",
    "#e7298a",
    "#66a61e",
    "#e6ab02",
    "#a6761d",
    "#666666",
] 

MAPBUFFER = 100 # for region mapping
visited_label = "V" # select character to represent visited regions

config = {'scrollZoom': True}

line_colour = "rgb(217,217,217)"
bg_colour = "white"
line_width = 0.5

default_layout_box_journal = dict(yaxis=dict(
        showgrid=True,
        zeroline=True,
        mirror=True,
        ticks="outside",
        tickcolor=line_colour,
        ticklen=5,
        linewidth=line_width, 
        linecolor=line_colour,
        gridcolor=line_colour,
        gridwidth=line_width,
        zerolinecolor=line_colour,
        zerolinewidth=line_width,
        separatethousands=True,
        tickformat=",",
    ),
        xaxis=dict(
            mirror=True,
            linewidth=line_width, 
            linecolor=line_colour,
            separatethousands=True,
            tickformat=",",
    ),
    paper_bgcolor=bg_colour,
    plot_bgcolor=bg_colour,
    font=dict(
        size=16,
        color="black",
        family="Arial",
    )
)

default_layout_journal = dict(yaxis=dict(
#        autorange=True,
        showgrid=True,
        zeroline=True,
        mirror=True,
        showline=True, 
        ticks="outside",
        tickcolor=line_colour,
        ticklen=5,
        linewidth=line_width, 
        linecolor=line_colour,
        gridcolor=line_colour,
        gridwidth=line_width,
        zerolinecolor=line_colour,
        zerolinewidth=line_width,
        separatethousands=True,
        tickformat=",",
    ),
        xaxis=dict(
            zeroline=True,
            mirror=True,
            showline=True, 
            ticks="outside",
            tickcolor=line_colour,
            ticklen=5,
            linewidth=line_width, 
            linecolor=line_colour,
            zerolinecolor=line_colour,
            zerolinewidth=line_width,
            separatethousands=True,
            tickformat=",",
    ),
    paper_bgcolor=bg_colour,
    plot_bgcolor=bg_colour,
    font=dict(
        size=16,
        color="black",
        family="Arial",
    )
)

#%% READ PICKLES

allhist = pd.read_pickle(dirname + "20250125-fullallhist.pkl")
activities = pd.read_pickle(dirname + "20250111-activities.pkl")
regionpivot = pd.read_pickle(dirname + "20250125-final-regionpivot-GMM-unique.pkl")

regionpolys = pd.read_pickle(dirname + "20250125-fullallregionpolys.pkl")
regionpolys = gpd.GeoDataFrame(regionpolys, geometry="geometry")
regionpolys = regionpolys.to_crs(epsg=4326)

#%% ADD REGION NAMES

clustermap_unique = {
    0: "Education",
    1: "Residences",
    2: "Workplaces",
    3: "Residences/Leisure",
    4: "Workplaces/Leisure",
}

regionpivot["region_name"] = regionpivot["GMM_cluster_unique"].map(clustermap_unique)

clusteralphamap = {
    0: "E",
    1: "R",
    2: "W",
    3: "L",
    4: "C",
}

regionpivot["region_alpha"] = regionpivot['GMM_cluster_unique'].map(clusteralphamap)

#%% GET REGION COUNTS

# count of region types by card
regionpivot['region_num'] = regionpivot.groupby(["Cardid","region_alpha"])['Total'].rank(method='first', ascending=False)
regionpivot['region_num'] = regionpivot['region_num'].astype(int) 

# create ID from alpha + type
# this assumes there will never be more than 9 regions of the same type
regionpivot['region_ID'] = regionpivot['region_alpha']+regionpivot['region_num'].astype(str)

# PUT REGIONS ONTO ACTIVITIES

# merge activities and on all_hist['Cardid','spatial_cluster'] to bring in 
# 'region_cluster'- note this is unique per card, not the labelled cluster type

activities = pd.merge(
    activities,
    allhist[["Card", "spatial_cluster", "region_cluster"]],
    left_on=["Cardid", "spatial_cluster"],
    right_on=["Card", "spatial_cluster"],
    how="left",
)

# merge on 'Cardid' and 'region_cluster' to bring in the 'GMM_cluster_unique'
activities = pd.merge(
    activities,
    regionpivot[["Cardid", "region_cluster", "GMM_cluster_unique", "region_name", 
                 "region_alpha", "region_ID", "region_num"]],
    left_on=["Cardid", "region_cluster"],
    right_on=["Cardid", "region_cluster"],
    how="left",
)# before running this, activities has length 5,014,122

activities = activities.dropna(
    axis="rows",
    subset=['Card']
) # includes all cards, not just those that have had regions generated - so 
# drop the NaNs
# this is removing the activities that weren't taken in the random slice in the previous work

activities = activities[activities['Cardid'].isin(regionpivot['Cardid'])]
# the only cards in regionpivot are the ones that have anchoring regions, 
# so only keep the activities (from all regions) from those cards

#%% LABEL VISITED REGIONS

activities['region_type'] = np.where(activities['region_alpha'].isna(), 'Visited', 'Anchor')

activities['final_regionID'] = np.where(activities['region_type']=='Visited', 
                                        visited_label+activities['region_cluster'].astype(str), 
                                        activities['region_ID'])

activities['final_act-region'] =   activities['activity_alpha'] + '-' + activities['final_regionID']

# now where region_alpha is still NaN, it's a visited region
activities['region_alpha'].fillna(visited_label, inplace=True)

#%% SUMMARISE REGIONS

regionsummary = activities[['Cardid', 'region_alpha', 'final_regionID', 
                            'region_type', 'Token', 'region_cluster']].drop_duplicates(
  subset = ['Cardid', 'final_regionID', 'region_cluster'],
  keep = 'last').reset_index(drop=True)

regionsummary['region_alpha'] = regionsummary['region_alpha'].fillna(visited_label)

regioncount = pd.pivot_table(regionsummary, index=['Cardid', 'Token'], 
                             columns='region_type', aggfunc='count', 
                             values='final_regionID')
regioncount = regioncount.fillna(0)
   
regioncount['Total'] = regioncount['Anchor'] + regioncount['Visited']
regioncount['Anchor_frac'] = regioncount['Anchor'] / regioncount['Total']
regioncount['Visited_frac'] = regioncount['Visited'] / regioncount['Total']
# note that this fraction isn't weighted by number of activities, just a straight
# split of the region types

# for identifying interesting cards
regioncount.sort_values(by='Total',ascending=False, inplace=True)
regioncount.reset_index(inplace=True)


#%% SUMMARISE CARDS

# summarise cards to make it easier to chart/investigate/choose what to look at
cards = activities["Cardid"].value_counts()
cards = pd.DataFrame(cards)
cards.reset_index(inplace=True)
cards.rename(columns={"Cardid": "Card"}, inplace=True)

# merge cards and regioncount to get a summary of regions and number 
# of uses in one dataframe
cards = pd.merge(cards, regioncount, left_on="Card", right_on="Cardid")
cards.drop(columns=["Cardid"], inplace=True)

# use 'count' to sort by number of uses, 'Total' by regions
cards.sort_values(by='Total',ascending=True, inplace=True)

print(cards[(cards["count"] > 80) & (cards["count"] < 150)])


#%% PLOT TO DETERMINE START OF DAY

# get cutover time - mod 24 of start of stay time and plotted
activities['daystart_h'] = activities['Start_h'].mod(24)
activities['daystart_round'] = round(activities['daystart_h']*2)/2

daystart_plot = pd.pivot_table(activities[['daystart_round','Start_h']], index=['daystart_round'], aggfunc='count')
daystart_plot.reset_index(inplace=True)
daystart_plot.rename(columns={'Start_h':'Count'}, inplace=True)

fig = px.bar(
    daystart_plot,
    x='daystart_round',
    y='Count',
    color_discrete_sequence=[mycolors_discrete[7]],
)

fig = px.histogram(activities['daystart_round'],
                   color_discrete_sequence=[mycolors_discrete[7]])

fig.update_layout(
    default_layout_journal,
    yaxis_title_text = 'Number of activities',
    xaxis_title_text = 'Time of day',
    showlegend=False,
)
fig.update_xaxes(range=[0, 24])

pyo.plot(fig, config=config)
filename = "routines_daystart"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=700, height=350)

#%% WORK OUT WHICH ACTIVITIES OCCUR IN SAME PERIOD
# and split those that go over the time between periods

TRAVELDAYSTART = 5

activities["Travel_day_start"] = (activities['Start_h']  - TRAVELDAYSTART)//24
activities["Travel_day_end"] = (activities['End_h']  - TRAVELDAYSTART)//24

PERIODLENGTH = 7 # how many days to group together in a sequence (set to 7 for a week)

activities['days'] = activities['Travel_day_end'] - activities['Travel_day_start']
activities['Travel_period_start'] = activities['Travel_day_start']//PERIODLENGTH
activities['Travel_period_end'] = activities['Travel_day_end']//PERIODLENGTH
activities['periods'] = activities['Travel_period_end'] - activities['Travel_period_start']

activities['periods']= activities['periods'].astype(int)
activities['periods_between'] = activities.apply(lambda row: [row['Travel_period_start'] + d for d in range(row['periods']+1)], axis=1)
del activities['periods']

activities = activities.explode('periods_between')

activities['Start_h'] = np.where(activities['Travel_period_start'] == activities['periods_between'], 
                                 activities['Start_h'],
                                 (activities['periods_between'])*(24*PERIODLENGTH))

activities['End_h'] = np.where(activities['Travel_period_end'] == activities['periods_between'], 
                                 activities['End_h'],
                                 (activities['periods_between']+1)*(24*PERIODLENGTH))

activities["Travel_period_start"] = activities['Start_h']//(24*PERIODLENGTH)
activities["Travel_period_end"] = activities['End_h']//(24*PERIODLENGTH)

# want to turn cumulative_h into the h of each period (i.e. 2h into period 1 comes 
# through same as 2h into period 3)
activities['Period_h'] = activities['Cumulative_h'] - activities['Travel_period_start']*(24*PERIODLENGTH)

activities['Day_h'] = activities['Period_h']%24

# where Start_h is negative, it's because the activity has been split across periods
# so rename the activity type and set the negative to zero
activities['activity_alpha'][activities['Period_h'] < 0] = "X" 
activities['Period_h'][activities['Period_h'] < 0] = 0

# BONUS EXTRA OPTION
# every sequence will now begin with this letter, but will have different lengths
# so is meainingless - can drop
# as they'll all have the same character now, just drop where activity_alpha = X
activities = activities[activities['activity_alpha'] != "X"]

#%% DROP SEQUENCES WITH ACTIVITIES OUTSIDE PERTH

geometry = [box(115.493774,-32.685620,116.180420,-31.447410)] # coast to Mt Helena, Manudurah to Yanchep
boxdf = gpd.GeoDataFrame(geometry=geometry)
boxdf = boxdf.set_crs("epsg:4326", allow_override=True)

# add a column to regionpolys that says whether or not each region is in the bbox
def in_box(row):
    return boxdf.contains(row['geometry']).any()

regionpolys['bbox check'] = regionpolys.apply(in_box, axis=1)

# put geometries onto activities
activities = pd.merge(activities, regionpolys[['Card','region_cluster', 'geometry', 'bbox check']], 
                      left_on=['Cardid', 'region_cluster'], right_on=['Card', 'region_cluster'], how="left")
activities = gpd.GeoDataFrame(activities, geometry='geometry', crs=4326)

activities.rename(columns={'Card_x':'Card'}, inplace=True)

activities_drop = pd.pivot_table(
    activities,
    values="Day_h",
    index=["Card","Travel_period_start"],
    columns="bbox check",
    fill_value=0,
    aggfunc="count",
)

activities_drop.reset_index(inplace=True)

# where at least one activity is outside the bbox, this sequence should be dropped
# note this brings up an exception if the data has already been run through this (i.e. there are no False)
activities_drop['to drop'] = np.where(activities_drop[False]>0,'Y','N')

# merge on the card and travel period start to label each activity with if it should be dropped
activities = pd.merge(activities, activities_drop[['Card','Travel_period_start', 'to drop']], 
                      left_on=['Card', 'Travel_period_start'], right_on=['Card', 'Travel_period_start'], how="left")

activities = activities[activities["to drop"] == "N"]

activities.drop("to drop", inplace=True, axis=1)

#%% CHECK IF WE NEED TO DEAL WITH TOKENS WITH MULTIPLE TYPES

card_info = activities[['Cardid','Token','Start_h']]
card_tokens = card_info[['Cardid','Token']].drop_duplicates()

card_token_counts = pd.DataFrame(card_tokens['Cardid'].value_counts())
card_token_counts.reset_index(inplace=True)
multi_cards = card_token_counts[card_token_counts['count']>1]

print(len(multi_cards)/len(card_token_counts)*100)
# 1.8% of cards have more than one token type in the month
# go with assume card has the token type it began the week with

#%% PIVOT BY CARD AND PERIOD

# create list for period_h, duration, regionID, region_alpha and activity_alpha 
# for each period/card

activities['Start_h'] = pd.to_numeric(activities['Start_h'], errors='coerce')

cardsum = activities[['Day_h','Token','Period_h','Duration','final_regionID','Distance_travel',
                      'activity_alpha','region_alpha','Cardid','Travel_period_start']].groupby(
                          ['Cardid', 'Travel_period_start'], as_index=False).agg({'Token':'first','Day_h':list, 'Period_h':list,
                                                                                  'Duration':(list,'sum'),
                                                                                  'final_regionID':list,
                                                                                  'Distance_travel':(list,'sum'),
                                                                                  'region_alpha':'sum',
                                                                                  'activity_alpha':'sum'})

cardsum.columns = [' '.join(col).strip() for col in cardsum.columns.values]
cardsum.rename(columns={'Token first':'Token','Period_h list':'Start_h list','Travel_period_start':'Period',
                        'final_regionID list':'region_ID list'}, inplace=True)

cardsum['Length'] = cardsum['Start_h list'].str.len()

#%% REMOVE INCOMPLETE SEQUENCES
# there are some days at the end of the month that don't have a complete sequence, so drop those

MAXPERIOD = cardsum['Period'].max()
cardsum = cardsum[cardsum['Period'] < MAXPERIOD]

#%% HISTOGRAM OF SEQUENCE LENGTH

fig = px.histogram(
    cardsum['Length'],
    nbins=100,
    color_discrete_sequence=[mycolors_discrete[7]],
)
fig.update_layout(
    default_layout_journal,
    yaxis_title_text = 'Number of sequences',
    xaxis_title_text = 'Sequence length',
    showlegend=False)
pyo.plot(fig, config=config)

filename = "routines_sequencelength"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=700, height=350)

#%% CREATE SPLIT POINT AND SAVE FILES

np.random.seed(42)

# allocate each sequence to a number between 1 and N
N = 100
cardsum["split"] = np.random.randint(1, N+1, cardsum.shape[0])

test = cardsum[(cardsum["split"] <= 20)]
test.reset_index(inplace=True)

#%% GENERATE ALL GRAPHS

allgraphs = []

start = timeit.default_timer()
for idx, row in test.iterrows():
    l = row['region_ID list']
    if len(l)>1:
        o = [(l[i], l[i+1]) for i in range(0,len(l)-1,1)]
        edge_counts = Counter(o)
        edge_counts = dict(edge_counts)
        G = nx.from_edgelist(edge_counts, create_using=nx.DiGraph())
        nx.set_edge_attributes(G, values = edge_counts, name = 'weight')
    else:
        G = nx.DiGraph()
        G.add_nodes_from(l)
    allgraphs.append(nx.to_dict_of_dicts(G))

print("Complete in " + str(timeit.default_timer() - start) + " seconds")


#%% GENERATE UNIQUE GRAPHS

test_unique = test.drop_duplicates(subset=['region_ID list'], keep='first')
# this is a unique list of regions, but not necessarily the unique graphs
# this is a way of making the pairwise distances faster - run
# over this part of the data then map back to the full dataset

allgraphs_unique = []

start = timeit.default_timer()
for idx, row in test_unique.iterrows():
    l = row['region_ID list']
    if len(l)>1:
        o = [(l[i], l[i+1]) for i in range(0,len(l)-1,1)]
        edge_counts = Counter(o)
        edge_counts = dict(edge_counts)
        G = nx.from_edgelist(edge_counts, create_using=nx.DiGraph())
        nx.set_edge_attributes(G, values = edge_counts, name = 'weight')
    else:
        G = nx.DiGraph()
        G.add_nodes_from(l)
    allgraphs_unique.append(nx.to_dict_of_dicts(G))

print("Complete in " + str(timeit.default_timer() - start) + " seconds")
 
mapping_AV = {'W2':'A', 'R1':'A', 'W1':'A', 'V0.0':'V', 'V2.0':'V', 'V5.0':'V', 'V4.0':'V', 'V3.0':'V', 'V1.0':'V',
        'L1':'A', 'R2':'A', 'V7.0':'V', 'L2':'A', 'L3':'A', 'C1':'A', 'V6.0':'V', 'V9.0':'V', 'V8.0':'V', 'L4':'A',
        'L5':'A', 'V15.0':'V', 'V14.0':'V', 'V10.0':'V', 'V16.0':'V', 'V17.0':'V', 'V12.0':'V',
        'V13.0':'V', 'V11.0':'V', 'C2':'A', 'W3':'A', 'E1':'A', 'V18.0':'V', 'R3':'A', 'V19.0':'V', 'E2':'A',
        'C3':'A', 'V20.0':'V', 'W4':'A', 'W5':'A', 'V21.0':'V', 'E3':'A', 'V22.0':'V', 'V25.0':'V',
        'V24.0':'V', 'V23.0':'V'}

#%%

G = nx.from_dict_of_dicts(allgraphs[1162], create_using=nx.DiGraph())
nx.set_node_attributes(G, mapping_AV, 'region_type')

labels = nx.get_node_attributes(G, 'region_type')
col_A = mycolors_discrete[1]
col_V = mycolors_discrete[2]
color_map = {'V': col_V, 'A':col_A,'W2':col_A, 'R1':col_A, 'W1':col_A, 'L1':col_A, 'R2':col_A, 
             'L2':col_A, 'L3':col_A, 'C1':col_A, 'L4':col_A,
       'L5':col_A, 'C2':col_A, 'W3':col_A, 'E1':col_A, 'R3':col_A, 'E2':col_A, 'C3':col_A, 'W4':col_A, 
       'W5':col_A, 
       'E3':col_A}
node_colors = [color_map[node[1]['region_type']] for node in G.nodes(data=True)]

nx.draw(G, labels = labels, node_color=node_colors, connectionstyle='arc3, rad=0.1', font_size=18, node_size=1000)  

#%% USEFUL FUNCTIONS

def create_graph(x):
    G = nx.from_dict_of_dicts(x, create_using=nx.DiGraph()) 
    G = nx.convert_node_labels_to_integers(G, label_attribute="label")
    nx.set_edge_attributes(G, values = edge_counts, name = 'weight')  
    
    for node1, node2, data in G.edges.data():
        G[node1][node2]['start_node'] = G.nodes[node1]['label']
        G[node1][node2]['end_node'] = G.nodes[node2]['label']
        G[node1][node2]['start_node_type'] = G.nodes[node1]['label'][0]
        G[node1][node2]['end_node_type'] = G.nodes[node2]['label'][0]
        
        if G.nodes[node1]['label'][:1]=="V":
            G.nodes[node1]['region_cluster'] = G.nodes[node1]['label'][3:]
            G.nodes[node1]['label'] = G.nodes[node1]['label'][:2]
        
    return G
 
def create_graph_AV(x):
    G = nx.from_dict_of_dicts(x, create_using=nx.DiGraph()) 
    nx.set_node_attributes(G, mapping_AV, 'region_type')
    G = nx.convert_node_labels_to_integers(G, label_attribute="label")
    nx.set_edge_attributes(G, values = edge_counts, name = 'weight')  
    
    for node1, node2, data in G.edges.data():
        G[node1][node2]['start_node'] = G.nodes[node1]['label']
        G[node1][node2]['end_node'] = G.nodes[node2]['label']
        G[node1][node2]['start_node_type'] = G.nodes[node1]['label'][0]
        G[node1][node2]['end_node_type'] = G.nodes[node2]['label'][0]
        
        if G.nodes[node1]['label'][:1]=="V":
            G.nodes[node1]['region_cluster'] = G.nodes[node1]['label'][3:]
            G.nodes[node1]['label'] = G.nodes[node1]['label'][:2]

    return G

def test_graph_isomorphism(x, y):    
    G1 = create_graph(x)
    G2 = create_graph(y)
    if G1.number_of_nodes() == G2.number_of_nodes():
        if nx.is_isomorphic(G1, G2):
            dist = 0 # if isomorphic, then distance is 0
        else:
            dist = 1 # set distance to 1 if not isomorphic. 
            # doesn't matter what this value is as only filter on where ==0 - this one could be anything
    else:
        dist = 1 # can't be isomorphic if have different number of nodes
    return dist

def test_graph_isomorphism_labelsAV(x, y):    
    G1 = create_graph_AV(x)
    G2 = create_graph_AV(y)
    nm = iso.categorical_node_match("region_type", None)
    if G1.number_of_nodes() == G2.number_of_nodes():
        if nx.is_isomorphic(G1, G2, node_match=nm):
            dist = 0 # if isomorphic, then distance is 0
        else:
            dist = 1 # set distance to 1 if not isomorphic. 
            # doesn't matter what this value is as only filter on where ==0 - this one could be anything
    else:
        dist = 1 # can't be isomorphic if have different number of nodes
    return dist

def divergence_calc(df, graphs, colname, metric):
    start = timeit.default_timer()

    transformed_strings = np.array(graphs).reshape(-1,1)
     
    if metric == "graph_iso_label_AV":
        dist = pdist(transformed_strings, lambda x,y: test_graph_isomorphism_labelsAV(x[0],y[0]))   
 
    if metric == "graph_iso":
        dist = pdist(transformed_strings, lambda x,y: test_graph_isomorphism(x[0],y[0]))

    dist = pd.DataFrame(dist, columns=["distance"])
    
    print(colname, ", metric:", metric, "complete in",str((timeit.default_timer() - start)/60),"minutes")

    return dist

def count_V_regions(row):
    x = sum(1 for s in row if 'V' in s[0])
    return x

def create_undirected_graph(x):
    G = nx.from_dict_of_dicts(x, create_using=nx.Graph()) 
    G = nx.convert_node_labels_to_integers(G, label_attribute="label")
    nx.set_edge_attributes(G, values = edge_counts, name = 'weight')  
    
    for node1, node2, data in G.edges.data():
        G[node1][node2]['start_node'] = G.nodes[node1]['label']
        G[node1][node2]['end_node'] = G.nodes[node2]['label']
        G[node1][node2]['start_node_type'] = G.nodes[node1]['label'][0]
        G[node1][node2]['end_node_type'] = G.nodes[node2]['label'][0]
        
        if G.nodes[node1]['label'][:1]=="V":
            G.nodes[node1]['region_cluster'] = G.nodes[node1]['label'][3:]
            G.nodes[node1]['label'] = G.nodes[node1]['label'][:2]
        
    return G

def get_num_edges(x):
    G1 = create_graph(allgraphs[x])
    return len(G1.edges)#, nx.diameter(G1), nx.radius(G1) # gives number of unique edges, degree, diameter and radius

def get_diameter(x):
    G1 = create_undirected_graph(allgraphs[x])
    return nx.diameter(G1)#, nx.diameter(G1), nx.radius(G1) # gives number of unique edges, degree, diameter and radius

def get_diameter_dir(x):
    G1 = create_graph(allgraphs[x])
    try: 
        diameter = nx.diameter(G1)
    except Exception:
        diameter = math.nan
    return diameter #, nx.diameter(G1), nx.radius(G1) # gives number of unique edges, degree, diameter and radius


def get_row_counts(colname):
    npmatrix = squareform(distances[colname])    
    rows, indices, inverse, counts = np.unique(npmatrix, axis=0, 
                                      return_index=True, 
                                      return_counts=True,
                                      return_inverse=True)
    inverse = pd.DataFrame(inverse, columns=['grouping'])

    return inverse

def draw_graph_nolabels(i):
    plt.figure() 
    G = nx.from_dict_of_dicts(allgraphs[i], create_using=nx.DiGraph())
    nx.draw(G, connectionstyle='arc3, rad=0.2', node_size=900) 

# Day 1 = Tuesday, so weekend = days 5 and 6 = hours 96-144
def count_weekend(row):
    x = sum((i>=96 and i<=144) for i in row)
    return x

#TRAVELDAYSTART = 5 already defined
TRAVELMORNINGSTART = 10
TRAVELAFTERNOONSTART = 15
TRAVELNIGHTSTART = 20

def count_early(row):
    x = sum(i<TRAVELMORNINGSTART for i in row)
    return x

def count_morning(row):
    x = sum((i>=TRAVELMORNINGSTART and i<TRAVELAFTERNOONSTART) for i in row)
    return x

def count_afternoon(row):
    x = sum((i>=TRAVELAFTERNOONSTART and i<TRAVELNIGHTSTART) for i in row)
    return x

def count_night(row):
    x = sum((i>=TRAVELNIGHTSTART) for i in row)
    return x


#%% OPTION 1: CALCULATE DISTANCE FOR RANDOM SAMPLE OF CARDS

x1 = allgraphs_unique[0]
y1 = allgraphs_unique[1]

test_graph_isomorphism(x1, y1)

#%%
x2 = {'V3.0': {'R1': {'weight': 2}, 'V3.0': {'weight': 1}}, 'R1': {'V3.0': {'weight': 1}}}
y2 = {'V2.0': {'R1': {'weight': 2}, 'V2.0': {'weight': 1}}, 'R1': {'V2.0': {'weight': 1}}}
test_graph_isomorphism(x2, y2)
# is isomorphic if you ignore the labels

#%%
test_graph_isomorphism_labelsAV(x2, y2)
# and thus of course is also isomorphic when looking at both region types

#%%
x3 = {'L1': {'R1': {'weight': 2}, 'L1': {'weight': 1}}, 'R1': {'L1': {'weight': 1}}}
y3 = {'V2.0': {'R1': {'weight': 2}, 'V2.0': {'weight': 1}}, 'R1': {'V2.0': {'weight': 1}}}
test_graph_isomorphism_labelsAV(x3, y3)
# not isomorphic because L1 is an anchoring region and V2.0 is a visited region

#%%

distances = pd.DataFrame()
print(len(test_unique), "sequences in dataset")
print(len(test_unique)*len(test_unique)/2-len(test_unique)/2, "distances to calculate")

distances['regionID graph iso'] = divergence_calc(test_unique, allgraphs_unique, 'region_ID list', 'graph_iso')
distances['regionID graph iso labels'] = divergence_calc(test_unique, allgraphs_unique, 
                                                         'region_ID list', 'graph_iso_label')
distances['regionID graph iso labels_AV'] = divergence_calc(test_unique, allgraphs_unique, 'region_ID list', 'graph_iso_label_AV')

distances.to_pickle(dirname + "20250920-distances.pkl")

#%% FINDING UNIQUE GRAPH SHAPES

inverse = get_row_counts('regionID graph iso')
inverse.rename(columns={'grouping':'iso_group'}, inplace=True)
test_unique['iso_group'] = inverse['iso_group'].values

inverse_labels = get_row_counts('regionID graph iso labels')
inverse_labels.rename(columns={'grouping':'iso_group labels'}, inplace=True)
test_unique['iso_group labels'] = inverse_labels['iso_group labels'].values 

inverse_labelsAV = get_row_counts('regionID graph iso labels_AV')
inverse_labelsAV.rename(columns={'grouping':'iso_group labels_AV'}, inplace=True)
test_unique['iso_group labelsAV'] = inverse_labelsAV['iso_group labels_AV'].values


#%%

test['region list'] = test['region_ID list'].apply(tuple) # list isn't hashable so turn into tuple
test_unique['region list'] = test_unique['region_ID list'].apply(tuple)

test = pd.merge(test, test_unique[['region list', 'iso_group', 'iso_group labels','iso_group labelsV', 'iso_group labelsAV']], 
                left_on='region list', right_on='region list', how='left')

#%% PLOT AN EXAMPLE

group = 14 # groups are numbered sequentially, the group number doesn't refer to the index
test_row = inverse[inverse['iso_group']==group].index.to_list()[0] # get the first index where this group occurs

draw_graph_nolabels(test_row)

#%% CALCULATE USEFUL STATS ON EACH SEQUENCE

# count of number of unique regions in each sequence
test['unique regions'] = test['region_ID list'].apply(np.unique)
test['region count'] = test['unique regions'].str.len()
test['seqID'] = test['Cardid'].astype(str)+'-'+test['Period'].astype(str)
test['V unique_reg'] = test['unique regions'].apply(count_V_regions)
test['act_weekend'] = test['Start_h list'].apply(count_weekend)
test['act_weekday'] = test['Length'] - test['act_weekend']
test['act_early'] = test['Day_h list'].apply(count_early)
test['act_morning'] = test['Day_h list'].apply(count_morning)
test['act_afternoon'] = test['Day_h list'].apply(count_afternoon)
test['act_night'] = test['Day_h list'].apply(count_night)
test['anchoring_reg_count'] = test['region count'] - test['V unique_reg']
test['visited_reg_count'] = test['V unique_reg']

test['num_edges'] = test.apply(lambda row: get_num_edges(row.name), axis=1)
test['diameter'] = test.apply(lambda row: get_diameter(row.name), axis=1)

test['diameter_dir'] = test.apply(lambda row: get_diameter_dir(row.name), axis=1)
# used to work out what % of the dataset would have infinite
# diameter if we used the directed version
# len(test[test['diameter_dir'].isna()])/len(test) = approx 22%


#%% PLOT OF COUNTS OF GRAPH TYPES

# reminder: columns are
#'iso_group' = ignoring labels
#'iso_group labelsAV' = label all visited regions as 'V' and all anchoring regions as 'A' (so should have even less unique)

counts = test["iso_group"].value_counts()
counts = pd.DataFrame(counts)
counts.reset_index(inplace=True)
counts['cumsum'] = counts['count'].cumsum()
counts['cum_percent'] = counts['cumsum']/counts['count'].sum()*100

countsAV = test["iso_group labelsAV"].value_counts()
countsAV = pd.DataFrame(countsAV)
countsAV.reset_index(inplace=True)
countsAV['cumsum'] = countsAV['count'].cumsum()
countsAV['cum_percent'] = countsAV['cumsum']/countsAV['count'].sum()*100

#%%
perc_interest = 90

print("To cover",perc_interest,"%:")
print("Ignore weights and labels:",len(counts[counts['cum_percent']<=perc_interest]), "of total", len(counts))
print("With all visited labelled V and anchoring labelled A:",len(countsAV[countsAV['cum_percent']<=perc_interest]), "of total", len(countsAV))


plotdf = pd.DataFrame()
plotdf = pd.concat([counts['cum_percent'], countsAV['cum_percent']], axis=1, ignore_index=True) 
plotdf.ffill(inplace=True)

plotdf.rename(columns={0:'No labels/weights', 1:'Visited labelled V', 2:'Visited labelled V and anchoring labelled A'}, inplace=True) 

plotdf['num'] = plotdf.index+1

plotdf1 = plotdf.head(n=100)
fig = px.line(plotdf1, x="num", y=['Visited labelled V and anchoring labelled A'],
              color_discrete_sequence=[mycolors_discrete[7]], 
              labels={
                       "value": "Cumulative %",
                       "num": "Number of graphs",
                       "variable":"Graph labelling",                      
                   }) 
fig.update_layout(yaxis_range=[0,100],
                  showlegend=False,)
fig.update_layout(default_layout_journal)
pyo.plot(fig, config=config)

filename = "routines_cumulativegraphcount"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=700, height=700)

#%% HISTOGRAM OF GRAPH COUNTS

fig = px.histogram(countsAV, x="count", histnorm='percent', color_discrete_sequence=[mycolors_discrete[7]], nbins=20000)
fig.update_layout(xaxis_title="Frequency of graph occurrence", yaxis_title="Percent of dataset")

fig.update_xaxes(
            zeroline=True,
            mirror=True,
            showline=True, 
            ticks="outside",
            tickcolor=line_colour,
            ticklen=5,
            linewidth=line_width, 
            linecolor=line_colour,
            zerolinecolor=line_colour,
            zerolinewidth=line_width,
            separatethousands=True,
            tickformat=",",
            range=[0, 100])

fig.update_yaxes(
        showgrid=True,
        zeroline=True,
        mirror=True,
        showline=True, 
        ticks="outside",
        tickcolor=line_colour,
        ticklen=5,
        linewidth=line_width, 
        linecolor=line_colour,
        gridcolor=line_colour,
        gridwidth=line_width,
        zerolinecolor=line_colour,
        zerolinewidth=line_width,
        separatethousands=True,
        tickformat=",",
        range=[0, 100],
    )

fig.update_layout(default_layout_journal)
pyo.plot(fig)

filename = "routines_histgraphcount"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=700, height=700)


#%% DRAW TOP N GRAPHS WITH NO LABELS IN FULL DATASET

n=5

groups = pd.DataFrame(test['iso_group'][test['diameter']>0].value_counts())
groups.reset_index(inplace=True)
groups.rename(columns={'iso_group':'group_id'}, inplace=True)
total_graphs = groups['count'].sum()
groups['percent'] = groups['count']/total_graphs*100
groups['cum_percent'] = groups['percent'].cumsum()


print(groups.head(10))

for i in range(0,n):
    
    groupid = groups['group_id'].loc[i]
    
    index_i = test.index[(test['iso_group']==groupid)][0] 
    
    seqID_interest = test['seqID'].iloc[index_i]
    
    seqID_info = test[test['seqID']==seqID_interest]
    graph_interest = seqID_info.index.values[0]
    
    print(seqID_interest)
    
    plt.figure((n+1)*i+1) #1, 7, 13...
    G = nx.from_dict_of_dicts(allgraphs[graph_interest], create_using=nx.DiGraph())
    nx.draw(G, connectionstyle='arc3, rad=0.1', font_size=18, node_size=1200, node_color=mycolors_discrete[1]) 

    plt.savefig(dirname+"figs\\svg\\"+'routines_nolabel_'+str(i)+".svg")


#%% DRAW TOP N GRAPHS WITH LABELS IN FULL DATASET

n=5

groups_l = pd.DataFrame(test['iso_group labelsAV'][test['diameter']>0].value_counts())
groups_l.reset_index(inplace=True)
groups_l.rename(columns={'iso_group labelsAV':'group_id'}, inplace=True)
total_graphs = groups_l['count'].sum()
groups_l['percent'] = groups_l['count']/total_graphs*100
groups_l['cum_percent'] = groups_l['percent'].cumsum()

print(groups_l.head(10))

for i in range(0,n):
    
    groupid = groups_l['group_id'].loc[i]
    
    index_i = test.index[(test['iso_group labelsAV']==groupid)][0] 
    
    seqID_interest = test['seqID'].iloc[index_i]
    
    seqID_info = test[test['seqID']==seqID_interest]
    graph_interest = seqID_info.index.values[0]
    
    print(seqID_interest)
    
    plt.figure((n+1)*i+1) #1, 7, 13...
    G = nx.from_dict_of_dicts(allgraphs[graph_interest], create_using=nx.DiGraph())
    nx.set_node_attributes(G, mapping_AV, 'region_type')
    labels = nx.get_node_attributes(G, 'region_type')
    node_colors = [color_map[node[1]['region_type']] for node in G.nodes(data=True)]
    nx.draw(G, labels = labels, node_color=node_colors, connectionstyle='arc3, rad=0.1', font_size=18, node_size=1200) 
        
    plt.savefig(dirname+"figs\\svg\\"+'routines_label_'+str(i)+".svg")

#%% CLUSTERING DATA PREPARATION

all_cols = ['num_edges', 'region count', 'anchoring_reg_count',
            'visited_reg_count','diameter', 'iso_group labelsAV', 'diameter_dir']
cluster_cols = ['num_edges', 'anchoring_reg_count',
            'visited_reg_count', 'diameter']

cluster_input = test[all_cols]
cluster_input = cluster_input[cluster_input['diameter']>0]
               
print("Length of input before dropping duplicates: ",len(cluster_input))
cluster_input = cluster_input.drop_duplicates(subset=cluster_cols+['iso_group labelsAV'])
 # include iso_group here so things with identical stats but different shape 
 # are still included
print("Length of input after dropping duplicates: ",len(cluster_input))
print(cluster_input.head(10))

#%% what percentage of cluster inputs would have infinite diameter?

len(cluster_input[cluster_input['diameter_dir'].isna()])/len(cluster_input)
# 49%

#%% HISTOGRAMS OF CLUSTER INPUTS

# To demonstrate distributions (and how little variation there is) before clustering

hist_input = pd.melt(cluster_input[cluster_cols])
hist_input['variable'] = np.where(hist_input['variable']=='num_edges', "Number of edges", hist_input['variable'])
hist_input['variable'] = np.where(hist_input['variable']=='anchoring_reg_count', "Number of anchoring regions", hist_input['variable'])
hist_input['variable'] = np.where(hist_input['variable']=='visited_reg_count', "Number of visited regions", hist_input['variable'])
hist_input['variable'] = np.where(hist_input['variable']=='diameter', "Diameter", hist_input['variable'])

fig = make_subplots(rows=2, cols=2,
                    shared_xaxes='all',
                    shared_yaxes='all',
                    vertical_spacing=0.09,
                    horizontal_spacing=0.04,
                    x_title="Value",
                    y_title="Frequency",
                    subplot_titles=("Number of anchoring regions", "Number of edges", "Number of visited regions", "Diameter"))

fig.add_trace(go.Histogram(x=hist_input['value'][hist_input['variable']=='Number of anchoring regions'], marker_color=mycolors_discrete[7]), row=1, col=1)
fig.add_trace(go.Histogram(x=hist_input['value'][hist_input['variable']=='Number of visited regions'], marker_color=mycolors_discrete[7]), row=2, col=1)
fig.add_trace(go.Histogram(x=hist_input['value'][hist_input['variable']=='Number of edges'], marker_color=mycolors_discrete[7]), row=1, col=2)
fig.add_trace(go.Histogram(x=hist_input['value'][hist_input['variable']=='Diameter'], marker_color=mycolors_discrete[7]), row=2, col=2)
fig.update_layout(default_layout_journal, showlegend=False)
fig.update_xaxes(
            zeroline=True,
            mirror=True,
            showline=True, 
            ticks="outside",
            tickcolor=line_colour,
            ticklen=5,
            linewidth=line_width, 
            linecolor=line_colour,
            zerolinecolor=line_colour,
            zerolinewidth=line_width,
            separatethousands=True,
            tickformat=",",
            range=[0, 20])

fig.update_yaxes(
        showgrid=True,
        zeroline=True,
        mirror=True,
        showline=True, 
        ticks="outside",
        tickcolor=line_colour,
        ticklen=5,
        linewidth=line_width, 
        linecolor=line_colour,
        gridcolor=line_colour,
        gridwidth=line_width,
        zerolinecolor=line_colour,
        zerolinewidth=line_width,
        separatethousands=True,
        tickformat=",",
        title_standoff = 50,
        range=[0, 2500],
        #title='Frequency'
    )

fig['layout']['annotations'][5]['y'] = 0.54 
pyo.plot(fig, config=config)

filename = "routines_clusterinputhist"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=1000, height=1000)

#%% NORMALISE Z-SCORE

def calc_z_score(df, col, suffix):
    outcol = col+suffix
    df[outcol] = (df[col]-df[col].mean())/df[col].std()
    
suffix = "_Z"

for i in range(0,len(cluster_cols)):
    calc_z_score(cluster_input, cluster_cols[i], suffix)

cluster_cols_suffix = [sub + suffix for sub in cluster_cols] 

#%% CLUSTER GRAPHS - GAUSSIAN MIXTURE MODEL

# set random state
init_state = 475

# To determine the appropriate amount of clusters
# Run GMM across 1 to 20 clusters and check AIC/BIC
n_components = np.arange(1, 20)
models = [GaussianMixture(n, random_state=init_state).fit(cluster_input[cluster_cols_suffix]) for n in n_components]

d = {"BIC": [m.bic(cluster_input[cluster_cols_suffix]) for m in models], 
      "AIC": [m.aic(cluster_input[cluster_cols_suffix]) for m in models]}
df = pd.DataFrame(data=d)

#%% PLOT TO DETERMINE NUMBER OF CLUSTERS
fig = px.line(
    df,
    color_discrete_sequence=mycolors_discrete,
    labels={"index": "Number of clusters", 
            "value": "", 
            "variable": "Criteria"},
)
fig.update_layout(default_layout_journal)
pyo.plot(fig, config=config)

filename = "routines_AICBIC"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=1800, height=700)


#%% TEST CLUSTER STABILITY

def hamming_distance(df, col1, col2):
    return len(df[df[col1]!=df[col2]])/len(df)

def calc_max_instability(n):
    return (n*(n-1)/2)/(n*n)

def calc_instability(num_clusters, num_subsamples, sample_size):
    np.random.seed(42)
    
    states = np.random.randint(1000, size=num_subsamples)

    for i in np.arange(0,num_subsamples):
        
        Y = cluster_input[cluster_cols_suffix].sample(n=sample_size, random_state=states[i])
        GMM = GaussianMixture(n_components=num_clusters, random_state=states[i]).fit(Y)
        sub_col = 'subsample_'+str(i)
        cluster_input[sub_col] = GMM.predict(cluster_input[cluster_cols_suffix])    
        means = GMM.means_
        
        if i==0:
            means0 = GMM.means_
        
        if i>0:
            dist = scidist.cdist(means0, means, 'euclidean')
            min_loc = np.argmin(dist, axis=0)     
            colmap = dict(zip(np.arange(0,num_clusters),min_loc))
            cluster_input[sub_col] = cluster_input[sub_col].map(colmap)
    
    features = cluster_input.iloc[:,-num_subsamples:]
    cluster_input.drop(columns=cluster_input.columns[-num_subsamples:], 
                       axis=1, inplace=True)
    features = features.transpose()
    
    distmatrix = pdist(features, metric='hamming')
    npmatrix = squareform(distmatrix) 
    
    inst_max = calc_max_instability(num_subsamples)
    
    inst = npmatrix.sum()/np.square(num_subsamples)/inst_max
    
    return inst

#%%

k_max = 12

val1 = [calc_instability(n, 15, int(round(0.75*len(cluster_input),0))) for n in np.arange(2,k_max)]
val2 = [calc_instability(n, 15, int(round(0.8*len(cluster_input),0))) for n in np.arange(2,k_max)]
val3 = [calc_instability(n, 15, int(round(0.85*len(cluster_input),0))) for n in np.arange(2,k_max)]
val4 = [calc_instability(n, 15, int(round(0.9*len(cluster_input),0))) for n in np.arange(2,k_max)]
val5 = [calc_instability(n, 15, int(round(0.95*len(cluster_input),0))) for n in np.arange(2,k_max)]

instability = {"num_clusters": [n for n in np.arange(2,k_max)], 
               "75%": [val1[i-2] for i in np.arange(2,k_max)],
               "80%": [val2[i-2] for i in np.arange(2,k_max)],
               "85%": [val3[i-2] for i in np.arange(2,k_max)],
               "90%": [val4[i-2] for i in np.arange(2,k_max)],
               "95%": [val5[i-2] for i in np.arange(2,k_max)]}

instability = pd.DataFrame(data = instability)

#%% PLOT OF CLUSTER INSTABILITY

fig = px.bar(
    instability,
    x="num_clusters", y=["75%", "80%", "85%", "90%", "95%"],
    color_discrete_sequence=mycolors_discrete,
    barmode="group",
    labels={'variable':'Sample size'}
)
fig.update_layout(default_layout_journal)
fig.update_layout(xaxis_title="Number of clusters",
                  yaxis_title="Instability",)
for i in np.arange(instability['num_clusters'].min(),instability['num_clusters'].max()):
        fig.add_shape(
            type="line", xref='x', yref='y2 domain',
                            x0=i+0.5, y0=0, x1=i+0.5, y1=1, line_color=line_colour, line_width=line_width)
fig.update_layout(yaxis_range=[0,1],     xaxis=dict(
        tickmode='linear',  # Ensures ticks are placed at regular intervals
        dtick=1             # Sets the interval between ticks to 1 unit
    ))

pyo.plot(fig, config=config)

filename = "routines_stability"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=1800, height=700)

#%% FIT GMM TO SELECTED NUMBER OF CLUSTERS
# From this plot, determine that the appropriate number of clusters

NUM_COMPONENTS = 7 

GMM = GaussianMixture(n_components=NUM_COMPONENTS, random_state=init_state).fit(cluster_input[cluster_cols_suffix])
colname_init = "Cluster_"+str(init_state)

cluster_input[colname_init] = GMM.predict(cluster_input[cluster_cols_suffix])
print(cluster_input[colname_init].value_counts())

means0 = GMM.means_
cov0 = GMM.covariances_

# BOXPLOT OF CLUSTERS

outbox = pd.melt(
    cluster_input,
    id_vars=[colname_init],
    value_vars=cluster_cols,
)

map_dict = {'num_edges':'Number edges', 'anchoring_reg_count':'Anchor regions', 'visited_reg_count':'Visited regions','diameter':'Diameter'}

outbox['variable'] = outbox['variable'].map(map_dict)

fig = px.box(
    outbox,
    x=colname_init,
    y="value",
    color="variable",
    color_discrete_sequence=mycolors_discrete,
    labels={'Cluster_475': "Cluster", "value": "Count", "variable": "Parameter"},
)
fig.update_layout(default_layout_box_journal)

fig.update_yaxes(
    range=(0, 20),
    constrain='domain'
)

for i in np.arange(0,outbox[colname_init].max()):
        fig.add_shape(
            type="line", xref='x', yref='y2 domain',
                            x0=i+0.5, y0=0, x1=i+0.5, y1=20, line_color=line_colour, line_width=line_width)

pyo.plot(fig, config=config)

filename = "routines_clusterboxplot"
fig.write_image(dirname+"figs\\dmkd\\"+filename+".svg", width=1800, height=700)

#%% PUT CLUSTERS BACK ONTO FULL DATASET

# remove the uniqueness - put the cluster back onto the full dataset

test = pd.merge(
    test,
    cluster_input[all_cols+[colname_init]], 
    left_on=all_cols,
    right_on=all_cols,
    how="left",
)

test[colname_init].value_counts()

test.rename(columns={'Token_x':'Token'}, inplace=True)
test.drop(columns='Token_y',inplace=True)

#%% 

groups_nolw = pd.DataFrame(test['iso_group'].value_counts())
groups_nolw.reset_index(inplace=True)
groups_nolw.rename(columns={'iso_group':'group_id'}, inplace=True)
total_graphs = groups_nolw['count'].sum()
groups_nolw['percent'] = groups_nolw['count']/total_graphs*100

print(groups_nolw.head(10))

#%% TOP N GRAPHS WITH LABELS IN EACH CLUSTER

n=5 # draw the top this many graphs

cluster_interest = 6 # update here and run manually, can be any number from 0 to 6

groups_l = pd.DataFrame(test['iso_group labelsAV'][test[colname_init]==cluster_interest].value_counts())
groups_l.reset_index(inplace=True)
groups_l.rename(columns={'iso_group labelsAV':'group_id'}, inplace=True)
total_graphs = groups_l['count'].sum()
groups_l['percent'] = groups_l['count']/total_graphs*100

print(total_graphs,"records in cluster",cluster_interest)
print(len(groups_l),"unique graphs with labels in cluster",cluster_interest)

print(groups_l.head(10))

for i in range(0,n):
    
    groupid = groups_l['group_id'].loc[i]
    
    index_i = test.index[(test['iso_group labelsAV']==groupid)&(test[colname_init]==cluster_interest)][0] 
    
    seqID_interest = test['seqID'].iloc[index_i]
    
    seqID_info = test[test['seqID']==seqID_interest]
    graph_interest = seqID_info.index.values[0]
    
    print(seqID_interest)
    
    plt.figure((n+1)*i+1) #1, 7, 13...
    G = nx.from_dict_of_dicts(allgraphs[graph_interest], create_using=nx.DiGraph())
    nx.set_node_attributes(G, mapping_AV, 'region_type')
    labels = nx.get_node_attributes(G, 'region_type')
    node_colors = [color_map[node[1]['region_type']] for node in G.nodes(data=True)]
    nx.draw(G, labels = labels, node_color=node_colors, 
            connectionstyle='arc3, rad=0.1', font_size=18, node_size=1000) 
        

#%% TOKEN TYPES BY CLUSTER

tokensummary = pd.melt(
    test,
    id_vars=[colname_init],
    value_vars='Token',
).groupby([colname_init, 'value']).count().reset_index()

totals_allocated = tokensummary.groupby(['value']).sum().reset_index()
totals_allocated= pd.DataFrame(totals_allocated)
totals_allocated.rename(columns={'variable':'total_allocated'}, inplace=True)

totals = tokensummary.groupby([colname_init]).sum().reset_index()
totals = pd.DataFrame(totals)
totals.rename(columns={'variable':'total_cluster'}, inplace=True)

tokensummary = pd.merge(tokensummary, totals_allocated[['value','total_allocated']], 
                        left_on='value', right_on='value',
                        how='left')

tokensummary = pd.merge(tokensummary, totals[[colname_init,'total_cluster']], 
                        left_on=colname_init, right_on=colname_init,
                        how='left')

tokensummary['perc_allocated'] = tokensummary['variable']/tokensummary['total_allocated']*100
tokensummary['perc_cluster'] = tokensummary['variable']/tokensummary['total_cluster']*100
tokensummary[colname_init] = tokensummary[colname_init].astype(str)

# perc_allocated = percentage of cards of this type that are allocated to this cluster
# perc_cluster = percentage of the cluster that this card makes up
# lift = (percent of this token type in this cluster) / (percent of this token type in dataset)
tokensummary['lift'] = (tokensummary['perc_cluster']/100)/(tokensummary['total_allocated']/tokensummary['variable'].sum())

#%% ACTIVITY WEEKDAY/WEEKEND SPLIT BY CLUSTER

weekendsummary = pd.melt(
    test,
    id_vars=[colname_init],
    value_vars=['act_weekend','act_weekday'],
)

weekendsummary = weekendsummary.groupby([colname_init, 'variable']).sum().reset_index() 

totals_allocated = weekendsummary[['variable','value']].groupby(['variable']).sum().reset_index()
totals_allocated= pd.DataFrame(totals_allocated)
totals_allocated.rename(columns={'value':'total_allocated'}, inplace=True)

totals = weekendsummary.groupby([colname_init]).sum().reset_index()
totals = pd.DataFrame(totals)
totals.rename(columns={'value':'total_cluster'}, inplace=True)

weekendsummary = pd.merge(weekendsummary, totals_allocated[['variable','total_allocated']], 
                        left_on='variable', right_on='variable',
                        how='left')

weekendsummary = pd.merge(weekendsummary, totals[[colname_init,'total_cluster']], 
                        left_on=colname_init, right_on=colname_init,
                        how='left')

weekendsummary['perc_allocated'] = weekendsummary['value']/weekendsummary['total_allocated']*100
weekendsummary['perc_cluster'] = weekendsummary['value']/weekendsummary['total_cluster']*100
weekendsummary[colname_init] = weekendsummary[colname_init].astype(str)

map_dict = {'act_weekday':'Weekday activities', 'act_weekend':'Weekend activities'}
weekendsummary['variable'] = weekendsummary['variable'].map(map_dict)

weekendsummary['lift'] = (weekendsummary['perc_cluster']/100)/(weekendsummary['total_allocated']/weekendsummary['value'].sum())


#%% ACTIVITY TIME OF DAY SPLIT BY CLUSTER

timesummary = pd.melt(
    test,
    id_vars=[colname_init],
    value_vars=['act_early', 'act_morning', 'act_afternoon', 'act_night'],
)

timesummary = timesummary.groupby([colname_init, 'variable']).sum().reset_index() 

totals_allocated = timesummary[['variable','value']].groupby(['variable']).sum().reset_index()
totals_allocated= pd.DataFrame(totals_allocated)
totals_allocated.rename(columns={'value':'total_allocated'}, inplace=True)

totals = timesummary.groupby([colname_init]).sum().reset_index()
totals = pd.DataFrame(totals)
totals.rename(columns={'value':'total_cluster'}, inplace=True)

timesummary = pd.merge(timesummary, totals_allocated[['variable','total_allocated']], 
                        left_on='variable', right_on='variable',
                        how='left')

timesummary = pd.merge(timesummary, totals[[colname_init,'total_cluster']], 
                        left_on=colname_init, right_on=colname_init,
                        how='left')

timesummary['perc_allocated'] = timesummary['value']/timesummary['total_allocated']*100
timesummary['perc_cluster'] = timesummary['value']/timesummary['total_cluster']*100

timesummary[colname_init] = timesummary[colname_init].astype(str)

map_dict = {'act_afternoon':'Afternoon', 'act_early':'Morning', 'act_morning':'Day','act_night':'Night'}
timesummary['variable'] = timesummary['variable'].map(map_dict)

timesummary['lift'] = (timesummary['perc_cluster']/100)/(timesummary['total_allocated']/timesummary['value'].sum())

#%% PLOT 2D HISTOGRAMS

def make_heatmap(df, yval, zval):
    fig = px.density_heatmap(df, x=colname_init, 
                             nbinsx=4,y=yval,
                             z=zval,histfunc="avg",
                             color_continuous_scale=["#EFEFEF",mycolors_discrete[1]],
                             category_orders={'variable':['Morning','Day','Afternoon','Night']},
                             text_auto=".2f",
                             labels={
                                 "value": " ",
                                 "variable": " ",
                                 colname_init: "Cluster",
                             },
                         )
    fig.update_layout(default_layout_journal)
    fig.update(layout_coloraxis_showscale=False)

    return fig

fig = make_heatmap(weekendsummary, "variable", "lift")
pyo.plot(fig, config=config)

fig = make_heatmap(timesummary, "variable", "lift")
pyo.plot(fig, config=config)

fig = make_heatmap(tokensummary, "value","lift")
pyo.plot(fig, config=config)
