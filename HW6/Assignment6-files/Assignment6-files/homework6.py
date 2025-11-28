import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math 
from matplotlib.ticker import MaxNLocator   # <-- new import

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
    centroid_indexes = np.random.choice(len(X), size=k, replace=True)
    centroids = X[centroid_indexes].astype(float).copy()
    # ######## ######## Your Code Ends ######## ########

    return centroids

def assign_clusters(X: np.ndarray, centroids: np.ndarray):
    # Initialize distance matrix
    num_points = len(X)
    num_centroids = len(centroids)
    dists = np.zeros((num_points, num_centroids))
    
    #get distance between each point and each centroid
    for point in range(num_points):  #loop through points
        for centroid in range(num_centroids):  #loop centroids
            squared_diff = 0
            for dim in range(X.shape[1]):
                squared_diff += (X[point, dim] - centroids[centroid, dim]) ** 2
            dists[point, centroid] = np.sqrt(squared_diff) #euclidean distance
            
    return np.argmin(dists, axis=1)  #get index of closest centroid


def update_centroids(X: np.ndarray, labels: np.ndarray, num_centroids: int, old_centroids):
    centroids = old_centroids.copy()
    for centroid in range(num_centroids):
        mask = (labels == centroid)
        if mask.any():
            centroids[centroid] = X[mask].mean(axis=0)
    return centroids


def sse_calculation(X: np.ndarray, labels: np.ndarray, centroids: np.ndarray):
    return ((X - centroids[labels]) ** 2).sum()


def kmeans(X, k):
    """
    Select K points as initial centroids
    :param X: numpy.array, float, n_samples * n_features, data matrix
    :param Y: numpy.array, int, n_samples, ground truth
    :param k: int, number of lcusters
    :return:
    """
    num_points = len(X)

    centroids = centroids_init(X, k)
    assignment = - np.ones(num_points, dtype=int)  # a placeholder
    sse_lst = []  # sse in each iteration

    # ######## ######## Your Code Starts ######## ########
    for _ in range(300):
        assignment = assign_clusters(X, centroids)
        centroids = update_centroids(X, assignment, k, centroids)
        sse = sse_calculation(X, assignment, centroids)
        sse_lst.append(sse)
    # ######## ######## Your Code Ends ######## ########

    return centroids, assignment, sse_lst

def entropy(counts, total):
    entropy = 0
    for count in counts:
        if count > 0:
            p = count / total
            entropy -= p * np.log(p + 1e-12)
    return entropy


def nmi_score(C, T):
    """
    Normalized Mutual Information
    :param C: numpy.array, int, cluster result
    :param T: numpy.array, int, ground truth
    :return: nmi
    """

    # ######## ######## Your Code Starts ######## ########
    #make them arrays
    C = np.asarray(C)
    T = np.asarray(T)
    
    # Check if both arrays have the same length
    if C.shape[0] != T.shape[0]:
        print("C and T lengths don't match")
        return
    n = len(C)

    labels_c, count_c = np.unique(C, return_counts=True) #clusters
    labels_t, count_t = np.unique(T, return_counts=True)  #ground truth

    #joint distribution table
    joint = {}
    for c, t in zip(C, T):
        joint[(c, t)] = joint.get((c, t), 0) + 1  #find TP rate

    #mutual information calculation
    mutual_info = 0.0
    for (c, t), nij in joint.items():
        probability_c = count_c[np.where(labels_c == c)][0] / n  #P(C)
        probability_t = count_t[np.where(labels_t == t)][0] / n  #P(T)
        probability_ct = nij / n  #P(C|T)
        
        mutual_info += probability_ct * np.log(probability_ct / (probability_c * probability_t) + 1e-12)

    #entropy calculation
    entropy_c = entropy(count_c, n)  #E(C)
    entropy_t = entropy(count_t, n)  #E(T)
    
    #normalize
    nmi = mutual_info / np.sqrt(entropy_c * entropy_t + 1e-12)

    # ######## ######## Your Code Ends ######## ########

    return nmi


def visualize(X, assignment):
    plt.scatter(X[:, 2], X[:, 3], c=assignment)
    plt.xlabel('petal_length')
    plt.ylabel('petal_width')
    plt.title('Iris Clustering')
    plt.show()


def run_best_seed(X, k, num_seeds=10):
    best_seed = None
    for seed in range(num_seeds):
        np.random.seed(seed)
        centroids, assign, sse_hist = kmeans(X, k)
        if best_seed is None or sse_hist[-1] < best_seed[2][-1]:
            best_seed = (centroids, assign, sse_hist, seed)
    return best_seed

# ------------------------------------------------------------
# Experiments for Assignment 6, Part 1  (uses visualize())
# ------------------------------------------------------------
def run_assignment6_part1():
    # ---- load Iris data ----
    X, Y, _ = load_iris()

    # ------------------------------------------------------------------
    # 1.  k = 3  –  visualize clusters & track SSE per iteration
    # ------------------------------------------------------------------
    centroids, assign, sse_hist, seed_used = run_best_seed(X, k=3, num_seeds=10)

    # (a) scatter plot using the provided helper
    visualize(X, assign)

    # (b) SSE vs iteration
    tol = 1e-9                                      # same tolerance as convergence test
    cutoff = len(sse_hist)                          # default: keep everything
    for i in range(1, len(sse_hist)):
        if abs(sse_hist[i] - sse_hist[i-1]) < tol:  # SSE has stabilized
            cutoff = i + 1                          # include this point, ignore the rest
            break

    sse_hist_trimmed = sse_hist[:cutoff]

    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(sse_hist_trimmed) + 1), sse_hist_trimmed, marker="o")
    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))   # <<< integer ticks only

    plt.xlabel("Iteration")
    plt.ylabel("SSE")
    plt.title("SSE vs Iterations (k=3)")
    plt.tight_layout()
    plt.show()

    final_sse = sse_hist_trimmed[-1]
    final_nmi = nmi_score(assign, Y)
    print(f"[k=3]  best seed = {seed_used}")
    print(f"Final SSE = {final_sse:.4f}")
    print(f"NMI       = {final_nmi:.4f}")
    # ------------------------------------------------------------------
    # 2.  Vary k = 2 … 10  –  record best SSE & NMI for each k
    # ------------------------------------------------------------------
    k_values = list(range(2, 11))
    best_sse = []
    best_nmi = []

    for k in k_values:
        _, assign_k, sse_hist_k, seed_k = run_best_seed(X, k, num_seeds=10)
        best_sse.append(sse_hist_k[-1])
        best_nmi.append(nmi_score(assign_k, Y))
        print(f"k={k:2d}  | best seed={seed_k} | SSE={sse_hist_k[-1]:.4f} | NMI={best_nmi[-1]:.4f}")

    # ----- SSE vs k -----
    plt.figure(figsize=(6, 4))
    plt.plot(k_values, best_sse, marker="o")
    plt.xlabel("k (clusters)")
    plt.ylabel("SSE (best of 10)")
    plt.title("SSE vs k")
    plt.tight_layout()
    plt.show()

    # ----- NMI vs k -----
    plt.figure(figsize=(6, 4))
    plt.plot(k_values, best_nmi, marker="o")
    plt.xlabel("k (clusters)")
    plt.ylabel("NMI (best of 10)")
    plt.title("NMI vs k")
    plt.tight_layout()
    plt.show()

    print("-" * 40)
    print(f"k with smallest SSE : {k_values[int(np.argmin(best_sse))]}")
    print(f"k with largest  NMI : {k_values[int(np.argmax(best_nmi))]}")

# ------------------------------------------------------------------
# Call the experiment runner when you want the figures + numbers
# ------------------------------------------------------------------

def main():
    # load data
    X, Y, _ = load_iris()

    # ######## ######## Your Code Starts ######## ########
    centroids, assign, sse_hist, seed = run_best_seed(X, 3)
    print(
        f"[k=3] best seed={seed} | SSE={sse_hist[-1]:.4f} | NMI={nmi_score(assign, Y):.4f}"
    )
    # visualize(X, assign)


    # ######## ######## Your Code Ends ######## ########



def test():
    X, Y = load_test_example()
    k = 2
    
    np.random.seed(0)
    centroids, assignment, sse_lst = kmeans(X, k)
    print(centroids, assignment)

    # centroids should be [10.3333, 10.3333] and [0.5, 0.5]
    # assignment should be [1, 1, 0, 0, 0]
    # last item of sse_lst should be 2.3333
    print(nmi_score(assignment, Y))
    run_assignment6_part1()
    # nmi should be 0.3640



if __name__ == '__main__':
    test()  # test case
    main()
