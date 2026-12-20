class Solution {
public:
    int longestConsecutive(TreeNode* root) {
        if (!root) return 0;
        vector<pair<TreeNode*, int>> st{{root, 1}};
        int ans = 0;
        while (!st.empty()) {
            auto [p, len] = st.back();
            st.pop_back();
            ans = max(ans, len);
            for (auto child : {p->left, p->right})
                if (child)
                    st.emplace_back(child, (long long)child->val - p->val == 1 ? len + 1 : 1);
        }
        return ans;
    }
};
