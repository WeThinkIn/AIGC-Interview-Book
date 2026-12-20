class Solution {
public:
    vector<int> boundaryOfBinaryTree(TreeNode* root) {
        if (!root) return {};
        vector<int> out{root->val};
        if (!root->left && !root->right) return out;
        for (auto p = root->left; p; p = p->left ? p->left : p->right)
            if (p->left || p->right) out.push_back(p->val);
        vector<TreeNode*> st{root};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            if (!p->left && !p->right) out.push_back(p->val);
            if (p->right) st.push_back(p->right);
            if (p->left) st.push_back(p->left);
        }
        int start = out.size();
        for (auto p = root->right; p; p = p->right ? p->right : p->left)
            if (p->left || p->right) out.push_back(p->val);
        reverse(out.begin() + start, out.end());
        return out;
    }
};
