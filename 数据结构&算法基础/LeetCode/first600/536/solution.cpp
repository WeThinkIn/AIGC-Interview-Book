class Solution {
public:
    TreeNode* str2tree(string s) {
        if (s.empty()) return nullptr;
        vector<pair<TreeNode*, int>> st;
        for (int i = 0; i < s.size();) {
            if (s[i] == '(') {
                if (s[i + 1] == ')') {
                    st.back().second++;
                    i += 2;
                } else
                    i++;
            } else if (s[i] == ')') {
                st.pop_back();
                i++;
            } else {
                int j = i++;
                while (i < s.size() && isdigit(s[i]))
                    i++;
                auto node = new TreeNode(stoi(s.substr(j, i - j)));
                if (!st.empty()) {
                    auto& [p, count] = st.back();
                    if (count++ == 0)
                        p->left = node;
                    else
                        p->right = node;
                }
                st.emplace_back(node, 0);
            }
        }
        return st.front().first;
    }
};
