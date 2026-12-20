class Solution {
public:
    vector<int> closestKValues(TreeNode* root, double target, int k) {
        vector<TreeNode*> lo, hi;
        while (root) {
            if (root->val <= target) {
                lo.push_back(root);
                root = root->right;
            } else {
                hi.push_back(root);
                root = root->left;
            }
        }
        vector<int> out;
        while (k--) {
            bool low =
                hi.empty() || (!lo.empty() && target - lo.back()->val <= hi.back()->val - target);
            auto& st = low ? lo : hi;
            auto p = st.back();
            st.pop_back();
            out.push_back(p->val);
            p = low ? p->left : p->right;
            while (p) {
                st.push_back(p);
                p = low ? p->right : p->left;
            }
        }
        return out;
    }
};
