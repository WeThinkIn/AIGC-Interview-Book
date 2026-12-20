class Solution {
public:
    int shortestWordDistance(vector<string>& wordsDict, string word1, string word2) {
        int last = -1, best = wordsDict.size();
        for (int i = 0; i < wordsDict.size(); i++) {
            if (wordsDict[i] != word1 && wordsDict[i] != word2) continue;
            if (last >= 0 && (word1 == word2 || wordsDict[i] != wordsDict[last]))
                best = min(best, i - last);
            last = i;
        }
        return best;
    }
};
