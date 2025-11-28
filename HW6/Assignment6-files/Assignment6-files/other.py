import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_iris(filepath='./iris.data'):
    feat_names = [
        'sepal_length',
        'sepal_width',
        'petal_length',
        'petal_width',
        'class',
    ]

    df = pd.read_csv(filepath, header=None, names=feat_names)

    X = np.array(df.iloc[:, :4])

    class2idx = {
        'Iris-setosa': 0,
        'Iris-versicolor': 1,
        'Iris-virginica': 2,
    }

    Y = np.array([class2idx[cls] for cls in df['class']])

    return X, Y, df


def load_test_example():
    X = np.array([
        [0, 1],
        [1, 0],
        [10, 10],
        [10, 11],
        [11, 10]
    ], dtype=float)

    Y = np.array([0, 1, 1, 1, 2])

    return X, Y


def centroids_init(X, k):
    """
    Select K points as initial centroids
    :param X: numpy.array, n_samples * n_features, data matrix
    :param k: int, number of lcusters
    :return:
    """
    np.random.seed(0)
    # ######## ######## Your Code Starts ######## ########
    
    centroids = set() #make it a set so search is O(1)
    
    while len(centroids) < k:
        rng = np.random.randint(0, X.shape[0])
        candidate_centroid = tuple(X[rng])
        if not candidate_centroid in centroids:
            centroids.add(candidate_centroid)
    # ######## ######## Your Code Ends ######## ########

    return list(centroids)


def kmeans(X, k):
    """
    Select K points as initial centroids
    :param X: numpy.array, float, n_samples * n_features, data matrix
    :param Y: numpy.array, int, n_samples, ground truth
    :param k: int, number of lcusters
    :return:
    """
    centroids = centroids_init(X, k)
    assignment = - np.ones(len(X), dtype=int)  # a placeholder
    sse_lst = []  # sse in each iteration
    cluster_list = {}

    # ######## ######## Your Code Starts ######## ########
    def euclidean_distance(point1, point2):
        return np.linalg.norm(point1 - point2)

    def assign_clusters(assignment):
        cluster_list.clear()
        #find the cluster it belongs to 
        #go through each point
        for i, point in enumerate(X):
            centroid_number = -1
            min_dist = np.inf
            #find the centroid it's closest to
            for number, centroid in enumerate(centroids):
                curr_dist = euclidean_distance(point, centroid)
                #update to minimum distance
                if curr_dist < min_dist:
                    min_dist = curr_dist
                    centroid_number = number
            #update assignment accoridngly
            assignment[i] = centroid_number

        #put them all into the cluster list
        for i in range(len(assignment)):
            if not cluster_list[i]:
                cluster_list[i] = tuple(X[i])
            else:
                cluster_list[i].append(tuple(X[i]))

    

    #now I wanna change the centroids and then assign clusters again and again until SSE remains the same
            


    # algorithm converges when SSE doesn't change
    
    


    # ######## ######## Your Code Ends ######## ########

    return centroids, assignment, sse_lst


def nmi_score(C, T):
    """
    Normalized Mutual Information
    :param C: numpy.array, int, cluster result
    :param T: numpy.array, int, ground truth
    :return: nmi
    """

    # ######## ######## Your Code Starts ######## ########


    # ######## ######## Your Code Ends ######## ########
    nmi = 0
    return nmi


def visualize(X, assignment):
    plt.scatter(X[:, 2], X[:, 3], c=assignment)
    plt.xlabel('petal_length')
    plt.ylabel('petal_width')
    plt.title('Iris Clustering')
    plt.show()


def main():
    # load data
    X, Y, _ = load_iris()

    # ######## ######## Your Code Starts ######## ########


    # ######## ######## Your Code Ends ######## ########


def test():
    X, Y = load_test_example()
    k = 2

    np.random.seed(0)
    centroids, assignment, sse_lst = kmeans(X, k)
    print(centroids, assignment, sse_lst)

    # centroids should be [10.3333, 10.3333] and [0.5, 0.5]
    # assignment should be [1, 1, 0, 0, 0]
    # last item of sse_lst should be 2.3333

    print(nmi_score(assignment, Y))

    # nmi should be 0.3640



if __name__ == '__main__':
    test()  # test case
    main()
