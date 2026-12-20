class Solution {
public:
    int ladderLength(string beginWord, string endWord, vector<string>& wordList) {
        unordered_set<string> words(wordList.begin(), wordList.end());
        if (!words.count(endWord)) return 0;
        unordered_set<string> left{beginWord}, right{endWord};
        words.erase(beginWord);
        words.erase(endWord);
        int steps = 1;
        while (!left.empty() && !right.empty()) {
            if (left.size() > right.size()) left.swap(right);
            unordered_set<string> next;
            steps++;
            for (auto w : left) {
                for (char& ch : w) {
                    char old = ch;
                    for (char c = 'a'; c <= 'z'; c++) {
                        ch = c;
                        if (right.count(w)) return steps;
                        if (words.erase(w)) next.insert(w);
                    }
                    ch = old;
                }
            }
            left.swap(next);
        }
        return 0;
    }
};
