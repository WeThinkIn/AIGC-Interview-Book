class Solution {
public:
    int distributeCandies(vector<int>& candyType) {
        unordered_set<int> seen;
        int limit = candyType.size() / 2;
        for (int x : candyType) {
            seen.insert(x);
            if (seen.size() == limit) return limit;
        }
        return seen.size();
    }
};
