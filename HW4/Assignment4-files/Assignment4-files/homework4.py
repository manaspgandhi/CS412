from itertools import combinations
import json
import copy

def apriori(transaction_filename, cost_filename, s, k, m):
    """
    transaction_filename: the name of the file containing the transactions
    cost_filename: the name of the file containing the costs
    s: the minimum support threshold
    k: the maximum sum of the costs of the items in the itemset
    m: the minimum price of the itemset
    """

    """
    Constraints:
    sum(S.Price) ≤ k
    min(S.Price) ≥ m
    """

    """
    Dictionary structure:
    Outer dictionary = key: scan number (starting from 1, int data type)
    Middle dictionary = value: a dictionary with key either c (for candidate item set) or f (frequent itemsets) (string type)
    Inner dictionary: value of c or f key: candidate or freuqent itemsets of corresponding scan (string type)
    Keys of inner dictionary = itemsets (strings) and values will be support of associated itemset (int)
    """
    apriori_result = {} # default initialization, this is the outer 

    # complete your code
    
    """
    fill_middle_outer: for updating the outer and middle dictionaries
    """
    def fill_middle_outer(inner_ck, inner_fk, middle, apriori_result, scan_count):
        middle.clear()
        middle["c"] = inner_ck
        middle["f"] = inner_fk
        apriori_result[int(scan_count)] = copy.deepcopy(middle)

    """
    get_support: for updating the supports of candidate_list after candidate itemset generation
    """
    def get_support(inner_ck):
        for item, support in inner_ck.items():
            inner_ck[item] = sum(all(letter in value for letter in item) for value in database.values())

    """
    fill_middle_outer: for finding the frequent patterns
    """ 
    def get_frequent(inner_fk, inner_ck):
        inner_fk.clear()
        for item, support in inner_ck.items():
            if inner_ck.get(item, -1) >= s and check_price_in_range(prices, item):
                inner_fk[item] = inner_ck[item]

    """
    fill_middle_outer: for finding the frequent patterns
    """
    def check_price(prices, item):
        total_price = 0
        for char in item:
            total_price += prices[char]

        return total_price

    """
    check_price_in_range: checks if the price is below k and above m
    """
    def check_price_in_range(prices, item):
        return check_price(prices, item) <= k and check_price(prices, item) >= m
    
    database = {}
    prices = {}
    scan_count = 0

    #fill in the database
    with open(transaction_filename, 'r') as file:
        transaction_id = 10
        for line in file:
            #remove newlines/spaces
            line = line.strip()
            if line:
                database[transaction_id] = line
                transaction_id += 10
    
    if not database:
        return {1:{"c":{}, "f":{}}}
    
    #fill in prices
    with open(cost_filename, 'r') as file:
        for line in file:
            if line.strip(): 
                #remove newlines/spaces
                item, price = line.strip().split(",")
                prices[item] = int(price)

    #outer dictionary = apriori_result: {key=scan number, value=middle dictionaries}
    #middle dictionaries: {key="c" or "f", value=inner dictionaries}
    ck = {} #candidate itemset of size k
    fk = {} #frequent itemset of size k
    middle = {}
    #inner dictionaries: {key=item, value=support}
    inner_ck = {} #inner dictionary for candidate itemset
    inner_fk = {} #inner dictionary for frequent itemset

    #FIRST SCAN:
    scan_count += 1
    #fill in the inner dictionaries
    for _, items in database.items():
        for item in items: #pass through database
            inner_ck[item] = 1 + inner_ck.get(item, 0) #basically if a certain item exists in that transaction then add 1 to its support
            
            #if that item value is higher than the support threshold then either add it to frequent candidates dictionary in or update it 
            #  
            if inner_ck.get(item, -1) >= s and check_price_in_range(prices, item):
                inner_fk[item] = inner_ck[item]

    #fill in middle and outer dictionary
    fill_middle_outer(inner_ck, inner_fk, middle, apriori_result, scan_count)    

    #SECOND SCAN:
    scan_count += 1 #another scan
    inner_ck.clear()

    #generate candidates
    for combo in combinations(inner_fk.keys(), scan_count):
        combo_key = ''.join(sorted(combo))
        inner_ck[combo_key] = 0
    
    if not inner_ck:
        return apriori_result
    get_support(inner_ck)
    get_frequent(inner_fk, inner_ck)
    fill_middle_outer(inner_ck, inner_fk, middle, apriori_result, scan_count)


    #ALL FOLLOWING SCANS:
    while inner_fk:
        scan_count += 1 #another scan
        inner_ck.clear()
        # need to generate candidates, then put em in ck, then count the fk from those
        prev_freq = apriori_result[scan_count-1]["f"]
        
        # candidate generation
        for item1, _ in prev_freq.items():
            for item2, _ in prev_freq.items():
                #We basically wanna check if the last letter of item1 = first letter of item2, and if item1[0] + item2[-1] exists as well 
                # item1_first, item1_last = item1[0], item1[-1]
                # item2_first, item2_last = item2[0], item2[-1] # AC BC CE BE (AC CE AE) 
                #if it exists add it to ck
                #item1_last == item2_first and ((item1_first+item2_last) in prev_freq)
                #sort 
                #i have one scan missing when for higher scans

                # for combo in combinations(inner_fk.keys(), len(item1)+1):
                #     union_set = set()
                #     for item in combo:
                #         union_set |= set(item)
                    
                # union_set = sorted(union_set)
                union_set = sorted(set(item1) | set(item2))
                if len(union_set) == 1 + len(item1):
                    valid = True
                    #prune
                    for combo in combinations(union_set, len(item1)):
                        if ''.join(combo) not in prev_freq:
                            valid = False
                            break
                    if valid == True:
                        new_item = ''.join(union_set)
                        inner_ck[new_item] = 0
            
        #just to not print the next cycle when its empty
        if not inner_ck:
            break
        get_support(inner_ck)
        get_frequent(inner_fk, inner_ck)
        fill_middle_outer(inner_ck, inner_fk, middle, apriori_result, scan_count)


    return apriori_result

# result = apriori(transaction_filename = "./sample_test_cases/hw4_sample_input_1.txt", cost_filename = "./sample_test_cases/hw4_sample_input_1_price.txt",
# s = 2, k = 20, m = 5)

# print(result)
