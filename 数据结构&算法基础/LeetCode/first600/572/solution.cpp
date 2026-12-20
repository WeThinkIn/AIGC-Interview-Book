class Solution {
public:
    bool isSubtree(TreeNode* root, TreeNode* subRoot) {
        if (!subRoot) return true;
        vector<int> pat;
        vector<TreeNode*> st{subRoot};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            pat.push_back(p ? p->val : INT_MIN);
            if (p) {
                st.push_back(p->right);
                st.push_back(p->left);
            }
        }
        vector<int> pi(pat.size());
        for (int i = 1, j = 0; i < pat.size(); i++) {
            while (j && pat[i] != pat[j])
                j = pi[j - 1];
            if (pat[i] == pat[j]) j++;
            pi[i] = j;
        }
        st.push_back(root);
        int j = 0;
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            int v = p ? p->val : INT_MIN;
            while (j && v != pat[j])
                j = pi[j - 1];
            if (v == pat[j] && ++j == pat.size()) return true;
            if (p) {
                st.push_back(p->right);
                st.push_back(p->left);
            }
        }
        return false;
    }
};
