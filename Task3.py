import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from Task1 import X_scaled, df

#task 3: business insights

#i need to redo clustering here to get labels
#k=4 was best from task 2
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_scaled)
print("clusters are assigned")

#calculations for the report
#1)revenue at risk
churn_mask = df['Churned'] == 1
risk_revenue = df[churn_mask]['Total_Amount_Spent'].sum()
total_revenue = df['Total_Amount_Spent'].sum()
risk_percentage = (risk_revenue / total_revenue) * 100

#2)cluster profiling
#group by cluster to see who is who
print("calculating cluster stats->")
#removed Customer_ID because it was dropped in task 1
cluster_stats = df.groupby('Cluster').agg({
    'Total_Amount_Spent': 'mean',
    'Purchase_Frequency': 'mean',
    'Satisfaction_Score': 'mean',
    'Age': 'mean',
    'Churned': 'mean'
}).round(2)

#find best and worst clusters automatically
best_cluster = cluster_stats['Total_Amount_Spent'].idxmax()
worst_cluster = cluster_stats['Churned'].idxmax()

#part A: summary
print("")
print("part A: summary")
print("----------------------------------------------------------------------------------------------------")
print("1)problem statement:")
print("i looked at why customers are leaving (churn) and how to group them.")
print("this is important because losing customers costs a lot of money.")

print("2)my way or the high way:")
print("i used random forest for classification and k-means for clustering.")
print("analyzed 1000 customers with demographics and buying history.")

print("3)findings:")
print(f"churn rate is really high: {df['Churned'].mean() * 100:.1f}%")
print(f"money at risk: ${risk_revenue:,.2f}")
print("purchase frequency is the biggest factor for churning")
print("found 4 diffrent customer groups")

print("4)bottom line:")
print("company is losing a lot of cash from inactive users.")
print(f"need to focus on cluster {worst_cluster} which is the high risk group.")
print("see recommendations below for details.")

#part B: detailed analysis
print("")
print("part B: detailed analysis")
print("-------------------------")

print("1)classification insights:")
print("random forest model showed that:")
print("purchase frequency is top driver (rare buyers leave)")
print("days since last purchase is second (inactivity is bad)")
print(f"total customers churned: {df['Churned'].sum()}")

print("2)clustering insights (segments):")
print("stats per cluster:")
print(cluster_stats)

print("segment breakdown:")
for i in range(4):
    #calculate size manually here since we dropped ID column
    size = len(df[df['Cluster'] == i])
    spend = cluster_stats.loc[i, 'Total_Amount_Spent']
    rate = cluster_stats.loc[i, 'Churned'] * 100

    print(f"cluster {i}: {size} people, avg spend ${spend}, churn rate {rate:.1f}%")
    if i == best_cluster:
        print("-> label: 'Loyal VIPs' (best customers)")
    elif i == worst_cluster:
        print("-> label: 'High Risk' (worst churn)")
    else:
        print("-> label: 'Standard' (average users)")

#part C: recommendations
print("part C: recommendations")
print("-------------------------------------------------------------------------------------------------------")

print("1)immediate actions:")
print(f"send discount email to cluster {worst_cluster} (15% off)")
print("push notification if they havent bought in 45 days")
print("survey the churned users to ask why")

print("2)strategic initiatives (6 months):")
print(f"make a vip club for cluster {best_cluster}")
print("add gameification to app to boost frequency")

print("3)roi estimation:")
#assuming i save 20% of at-risk revenue
savings = risk_revenue * 0.20
print(f"total risk: ${risk_revenue:,.2f}")
print("if i save 20% of them:")
print(f"estimated savings: ${savings:,.2f}")

print("4)implementation:")
print("marketing team does the emails")
print("need about 5k budget")
print("success = lower churn rate next quarter")

print("task 3 done finaly")