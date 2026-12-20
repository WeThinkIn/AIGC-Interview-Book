class Solution {
public:
    TreeNode* buildTree(vector<int>& preorder, vector<int>& inorder) {
        if (preorder.empty()) return nullptr;
        auto root = new TreeNode(preorder[0]);
        vector<TreeNode*> stack{root};
        int j = 0;
        for (int i = 1; i < preorder.size(); i++) {
            auto parent = stack.back();
            auto child = new TreeNode(preorder[i]);
            if (parent->val != inorder[j])
                parent->left = child;
            else {
                while (!stack.empty() && stack.back()->val == inorder[j]) {
                    parent = stack.back();
                    stack.pop_back();
                    j++;
                }
                parent->right = child;
            }
            stack.push_back(child);
        }
        return root;
    }
};
