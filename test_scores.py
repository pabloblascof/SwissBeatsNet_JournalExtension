# challenge score implementation was changed, let's test if we get different scores

import numpy as np
from helper_code_patched import compute_challenge_score as new_score

# old challenge score implementation before they changed it
def old_score(labels, outputs, max_fraction_positive = 0.05):
    # Check the data.
    assert len(labels) == len(outputs)
    num_instances = len(labels)
    max_num_positive_instances = int(max_fraction_positive * num_instances)

    # Convert the data to NumPy arrays, as needed, for easier indexing.
    labels = np.asarray(labels, dtype=np.float64)
    outputs = np.asarray(outputs, dtype=np.float64)

    # Collect the unique output values as the thresholds for the positive and negative classes.
    thresholds = np.unique(outputs)
    thresholds = np.append(thresholds, thresholds[-1] + 1)
    thresholds = thresholds[::-1]
    num_thresholds = len(thresholds)

    idx = np.argsort(outputs)[::-1]

    # Initialize the TPs, FPs, FNs, and TNs with no positive outputs.
    tp = np.zeros(num_thresholds)
    fp = np.zeros(num_thresholds)
    fn = np.zeros(num_thresholds)
    tn = np.zeros(num_thresholds)

    tp[0] = 0
    fp[0] = 0
    fn[0] = np.sum(labels == 1)
    tn[0] = np.sum(labels == 0)

    # Update the TPs, FPs, FNs, and TNs using the values at the previous threshold.
    i = 0
    for j in range(1, num_thresholds):
        tp[j] = tp[j-1]
        fp[j] = fp[j-1]
        fn[j] = fn[j-1]
        tn[j] = tn[j-1]

        while i < num_instances and outputs[idx[i]] >= thresholds[j]:
            if labels[idx[i]] == 1:
                tp[j] += 1
                fn[j] -= 1
            else:
                fp[j] += 1
                tn[j] -= 1
            i += 1

    # Find the true positive rate so that the number of positive model outputs are no more than 5% of the total instances.
    k = num_thresholds
    for j in range(1, num_thresholds):
        if tp[j] + fp[j] > max_num_positive_instances:
            k = j - 1
            break

    if tp[k] + fn[k] > 0:
        tpr = tp[k] / (tp[k] + fn[k])
    else:
        tpr = float('nan')

    return tpr

def check_scores_match(labels: np.ndarray, probs: np.ndarray):
    old = old_score(labels, probs)
    new = new_score(labels, probs)

    print(old, new)

    if np.isnan(old) and np.isnan(new):
        return 

    if not np.isclose(old, new, atol=1e-6):
        print(
            f"Mismatch found!\n"
            f"Old score: {old}\n"
            f"New score: {new}\n"
            f"Labels: {labels}\n"
            f"Probs: {probs}"
        )

if __name__ == "__main__":
    NUM_ITS = 10
    
    '''
    ####  RAND LABELS  ####
    for i in range(NUM_ITS):
        print(i)
        labels = (np.random.rand(200) < 0.5).astype(np.uint8)
        probs = np.random.rand(200)
        check_scores_match(labels, probs)

    ####  ALL 0s  ####
    for i in range(NUM_ITS):
        print(i)
        labels = np.zeros(200)
        probs = np.random.rand(200)
        check_scores_match(labels, probs)

    ####  ALL 1s  ####
    for i in range(NUM_ITS):
        print(i)
        labels = np.ones(200)
        probs = np.random.rand(200)
        check_scores_match(labels, probs)

    ####  MATCH RAND  ####
    for i in range(NUM_ITS):
        print(i)
        labels = (np.random.rand(200) < 0.5).astype(np.uint8)
        probs = labels
        check_scores_match(labels, probs)

    ####  MATCH 0s  ####
    for i in range(NUM_ITS):
        print(i)
        labels = np.zeros(200)
        probs = labels
        check_scores_match(labels, probs)

    ####  MATCH 1s  ####
    for i in range(NUM_ITS):
        print(i)
        labels = np.ones(200)
        probs = labels
        check_scores_match(labels, probs)
    '''

    for i in range(NUM_ITS):
        print(i)
        labels = np.zeros(200)
        probs = np.random.rand(200)
        check_scores_match(labels, probs)

    print("same")