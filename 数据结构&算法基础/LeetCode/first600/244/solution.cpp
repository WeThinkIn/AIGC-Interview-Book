class WordDistance {
    unordered_map<string, vector<int>> pos;

public:
    WordDistance(vector<string>& wordsDict) {
        for (int i = 0; i < wordsDict.size(); i++)
            pos[wordsDict[i]].push_back(i);
    }
    int shortest(string word1, string word2) {
        const auto& a = pos.at(word1);
        const auto& b = pos.at(word2);
        int i = 0, j = 0, best = INT_MAX;
        while (i < a.size() && j < b.size()) {
            best = min(best, abs(a[i] - b[j]));
            if (a[i] < b[j])
                i++;
            else
                j++;
        }
        return best;
    }
};
