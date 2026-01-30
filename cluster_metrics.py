from sklearn.metrics import *

def measureClustering(z, listResult):
    '''
    Measure clustering without labels
    return:
    silhouette, calinski_harabasz_score(Variance Ratio Criterion), davies_bouldin_score

    silhouette: most important
    davies_bouldin_score: lower the better, others: higher the better

    https://scikit-learn.org/stable/auto_examples/cluster/plot_kmeans_silhouette_analysis.html
    https://scikit-learn.org/stable/modules/clustering.html#calinski-harabasz-index
    https://scikit-learn.org/stable/modules/clustering.html#davies-bouldin-index
    '''
    silhouette = silhouette_score(z, listResult)
    chs = calinski_harabasz_score(z, listResult)
    dbs = davies_bouldin_score(z, listResult)
    return silhouette, chs, dbs

