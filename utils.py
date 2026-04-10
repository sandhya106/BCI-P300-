import matplotlib.pyplot as plt

def plot_p300(epochs, labels):
    p300 = epochs[labels == 1]
    non_p300 = epochs[labels == 0]

    p300_mean = p300.mean(axis=0)
    non_mean = non_p300.mean(axis=0)

    plt.plot(p300_mean[:,0], label='P300')
    plt.plot(non_mean[:,0], label='Non-P300')

    plt.legend()
    plt.title("P300 vs Non-P300")
    plt.show()