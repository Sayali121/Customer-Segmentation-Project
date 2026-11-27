import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
st.set_page_config(page_title="Customer Segmentation",layout="wide")
st.title("Customer Segmentation Project")
st.caption("Behavioral and demographic segmentation using K-Means")
df=pd.read_csv("customer_data.csv")
features=["Age","Annual_Income","Purchase_Frequency_Quarterly","Average_Spend","Days_Since_Last_Purchase"]
with st.sidebar:
    st.header("Settings")
    k=st.slider("Number of customer segments",2,6,3)
X=StandardScaler().fit_transform(df[features])
df["Segment"]=KMeans(n_clusters=k,random_state=42,n_init=10).fit_predict(X).astype(str)
c1,c2,c3=st.columns(3); c1.metric("Customers",len(df)); c2.metric("Segments",k); c3.metric("Average Spend",f"₹{df.Average_Spend.mean():,.0f}")
left,right=st.columns(2)
left.plotly_chart(px.scatter(df,x="Annual_Income",y="Average_Spend",color="Segment",title="Income vs Average Spend"),use_container_width=True)
right.plotly_chart(px.box(df,x="Segment",y="Purchase_Frequency_Quarterly",color="Segment",title="Purchase Frequency by Segment"),use_container_width=True)
profile=df.groupby("Segment")[features].mean().round(2).reset_index()
st.subheader("Segment Profiles"); st.dataframe(profile,use_container_width=True)
st.plotly_chart(px.bar(profile,x="Segment",y="Average_Spend",title="Average Spend per Segment"),use_container_width=True)
st.subheader("Customer Records"); st.dataframe(df,use_container_width=True)
st.download_button("Download segmented data",df.to_csv(index=False),"segmented_customers.csv","text/csv")
