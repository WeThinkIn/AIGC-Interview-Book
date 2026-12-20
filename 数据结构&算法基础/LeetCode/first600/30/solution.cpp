class Solution {
public:
    vector<int> findSubstring(string s, vector<string>& words) {
        int len = words[0].size(), count = words.size(), n = s.size();
        vector<int> out;
        if (n < count * len) return out;
        unordered_map<string_view, int> id;
        vector<int> need;
        for (auto& w : words) {
            auto [it, added] = id.emplace(w, need.size());
            if (added) need.push_back(0);
            need[it->second]++;
        }
        string_view all(s);
        for (int start = 0; start < len && start + count * len <= n; start++) {
            vector<int> seen(need.size());
            deque<int> window;
            for (int i = start; i + len <= n; i += len) {
                auto it = id.find(all.substr(i, len));
                if (it == id.end()) {
                    while (!window.empty()) {
                        seen[window.front()]--;
                        window.pop_front();
                    }
                    continue;
                }
                int k = it->second;
                seen[k]++;
                window.push_back(k);
                while (seen[k] > need[k]) {
                    seen[window.front()]--;
                    window.pop_front();
                }
                if (window.size() == count) out.push_back(i + len - count * len);
            }
        }
        return out;
    }
};
