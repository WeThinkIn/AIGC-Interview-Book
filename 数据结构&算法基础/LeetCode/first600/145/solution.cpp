class Solution {
public:
    vector<int> postorderTraversal(TreeNode* root) {
        vector<int> out;
        vector<TreeNode*> st;
        if (root) st.push_back(root);
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            out.push_back(p->val);
            if (p->left) st.push_back(p->left);
            if (p->right) st.push_back(p->right);
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
