class Solution {
public:
    vector<vector<int>> outerTrees(vector<vector<int>>& trees) {
        sort(trees.begin(), trees.end());
        auto cross = [](const auto& a, const auto& b, const auto& c) {
            return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        };
        int n = trees.size();
        vector<char> seen(n);
        for (int pass = 0; pass < 2; pass++) {
            vector<int> st;
            for (int i = 0; i < n; i++) {
                int p = pass ? n - 1 - i : i;
                while (st.size() >= 2 &&
                       cross(trees[st[st.size() - 2]], trees[st.back()], trees[p]) < 0)
                    st.pop_back();
                st.push_back(p);
            }
            for (int x : st)
                seen[x] = 1;
        }
        vector<vector<int>> out;
        for (int i = 0; i < n; i++)
            if (seen[i]) out.push_back(trees[i]);
        return out;
    }
};
