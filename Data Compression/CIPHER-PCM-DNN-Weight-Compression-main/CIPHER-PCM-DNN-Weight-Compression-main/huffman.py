"""
huffman.py
==========
Huffman Coding Tree Construction, Bit Code Calculation, Encoding, and Decoding.
"""
from collections import Counter # A dictionary for counting hashable objects. Elements are the keys and their counts are the values of the keys
import numpy as np
import heapq # provides heapify, heappop and heappush for the huffman algorithm


# defining a single node in the Huffman tree
class HuffmanNode:
    # defining the init constructor (which runs every time a new instance of this class is made)
    def __init__(self, symbol=None, freq=0):
        self.symbol = symbol # store the value of the node. defaults to None
        self.freq = freq # stores the frequency count of the node. Defaults to 0. It is the frequency for a leaf node, and  for an internal node it is the sum of frequencies of all child nodes
        # right and left subtrees
        self.left = None
        self.right = None

    # defines a less than (lt) function. Compares 2 huffman nodes based on their frequencies, to maintain the min-heap property
    def __lt__(self, other):
        return self.freq < other.freq

def build_huffman_tree(data):

    # frequency counting
    frequency = Counter(data)

    # Creates huffman node for each unique symbol, and puts them into a min-heap priority queue.
    priority_queue = [HuffmanNode(symbol=sym, freq=freq) for sym, freq in frequency.items()]
    heapq.heapify(priority_queue)

    ''' Constructing the Huffman tree.
    It runs until only the root is left
    It pops the 2 nodes with lowest frequencies, left and right
    It makes a new node (merged) whose freq is the sum of left and right
    It assigns left and right as the left and right children of the merged node
    It adds merged to the heap
    '''
    while len(priority_queue) > 1:
        left = heapq.heappop(priority_queue)
        right = heapq.heappop(priority_queue)
        merged = HuffmanNode(freq=left.freq + right.freq)
        merged.left = left
        merged.right = right
        heapq.heappush(priority_queue, merged)

    ''' The return statement: The  root of the Huffman tree with the root being the sum of frequencies of all children. The closer a symbol (leaf node) is to the root, the more frequent it is. '''
    return priority_queue[0]


def calculate_tree_size(node, size_per_symbol=8, size_per_freq=32):

    # base case
    if node is None:
        return 0

    # size of the current node
    node_size = size_per_freq
    if node.symbol is not None: # i.e. leaf node stores a symbol
        node_size += size_per_symbol

    # recursively calculate the size of the left and right subtrees
    left_size = calculate_tree_size(node.left, size_per_symbol, size_per_freq)
    right_size = calculate_tree_size(node.right, size_per_symbol, size_per_freq)

    # Return the full size of the tree
    return node_size + left_size + right_size


def build_huffman_codes(node, code="", codebook=None):

    # code: binary string as a path from root to current node. 0 for every left turn and 1 for every right turn
    # codebook: A dictionary that stores the final code mapping. 

    # if codebook does not exist
    if codebook is None:
        codebook = {}

    # if the node is a leaf node
    if node.symbol is not None:
        codebook[node.symbol] = code
        return codebook

    # recursive cases
    if node.left:
        build_huffman_codes(node.left, code + "0", codebook)
    if node.right:
        build_huffman_codes(node.right, code + "1", codebook)

    return codebook

# for example if a is "00" and b is "10" then encoding ab will return the string "0010"
def encode(data, codebook):
    return "".join(codebook[sym] for sym in data)

# for decoding a huffman encodded data
def decode(encoded_data, huffman_tree):
    decoded_output = []
    current_node = huffman_tree

    for bit in encoded_data:
        if bit == "0":
            current_node = current_node.left
        else: # bit == "1"
            current_node = current_node.right

        if current_node.symbol is not None: # i.e. checks if the node is a leaf. If it is a leaf node then the symbol is appended to the output
            decoded_output.append(current_node.symbol)
            current_node = huffman_tree

    return np.array(decoded_output, dtype=type(decoded_output[0]))