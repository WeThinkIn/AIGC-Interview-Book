class Solution {
public:
    TreeNode* buildTree(vector<int>& inorder, vector<int>& postorder) {
        if (postorder.empty()) return nullptr;
        auto root = new TreeNode(postorder.back());
        vector<TreeNode*> path{root};
        int k = int(inorder.size()) - 1;
        for (int i = k - 1; i >= 0; i--) {
            auto p = path.back(), child = new TreeNode(postorder[i]);
            if (p->val != inorder[k])
                p->right = child;
            else {
                while (!path.empty() && path.back()->val == inorder[k]) {
                    p = path.back();
                    path.pop_back();
                    k--;
                }
                p->left = child;
            }
            path.push_back(child);
        }
        return root;
    }
};
