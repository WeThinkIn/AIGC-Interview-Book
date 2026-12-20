class Solution {
public:
    int maxProduct(vector<string>& words) {
        int best = 0;
        vector<int> masks(words.size());
        for (int i = 0; i < words.size(); i++) {
            for (char c : words[i])
                masks[i] |= 1 << (c - 'a');
            for (int j = 0; j < i; j++)
                if (!(masks[i] & masks[j]))
                    best = max(best, (int)(words[i].size() * words[j].size()));
        }
        return best;
    }
};
