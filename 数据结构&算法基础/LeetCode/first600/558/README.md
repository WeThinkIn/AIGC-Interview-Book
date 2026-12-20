# 558. 四叉树交集

中等 · 算法 · [原题](https://leetcode.cn/problems/logical-or-of-two-binary-grids-represented-as-quad-trees/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../557/README.md) · [下一题](../559/README.md)

对两棵四叉树表示的二值矩阵按位取逻辑或，返回压缩后的四叉树。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/logical-or-of-two-binary-grids-represented-as-quad-trees/submissions/764054929/) | 61/61 | 65 ms | 50.00% | 19.5 MB | 83.93% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/logical-or-of-two-binary-grids-represented-as-quad-trees/submissions/764161496/) | 61/61 | 64 ms | 55.36% | 19.5 MB | 91.07% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 按逻辑或短路，并归并同值叶节点

有一侧是全一叶节点，整块结果就为一。遇到全零区域可直接沿用另一侧。其余情况分别合并四个象限，最后尝试压缩四个叶节点。

### 为什么成立

两棵树每次递归都对应矩阵中的同一块。叶节点直接使用逻辑或的恒等式，内部节点分区独立求值后合并，逐格结果保持一致。

时间复杂度为 `O(k)，k 为比较的节点对数`，辅助空间为 `O(h) 递归栈`。

### 边界条件

题名中有“交集”，实际要求是逻辑或。返回值会共享未修改的输入子树，后续若需要独立修改应先复制。

### Python 3 · 基础解

```python
class Solution:
    def intersect(self, quadTree1, quadTree2):
        def merge(a, b):
            if a.isLeaf:
                return a if a.val else b
            if b.isLeaf:
                return b if b.val else a
            tl = merge(a.topLeft, b.topLeft)
            tr = merge(a.topRight, b.topRight)
            bl = merge(a.bottomLeft, b.bottomLeft)
            br = merge(a.bottomRight, b.bottomRight)
            if (
                tl.isLeaf
                and tr.isLeaf
                and bl.isLeaf
                and br.isLeaf
                and tl.val == tr.val == bl.val == br.val
            ):
                return tl
            return Node(False, False, tl, tr, bl, br)

        return merge(quadTree1, quadTree2)
```

## 命中叶子即复用子树，合并同值象限

直接递归调用求交接口。遇到常量区域时用按位或的恒等式提前结束，两个内部区域则逐象限处理并检查是否可压缩。

真与任意区域做或得到真，假与任意区域做或得到原区域。四个子区域相同且都是叶子时返回其中一个叶子即可表示整个区域。

时间为 O(v)，v 为实际处理的节点对数，辅助空间为 O(h)，h 为递归深度，不计输出。输入子树可能与输出共享，调用者后续若要独立修改，应另行复制节点。

### Python 3 · 对照解

```python
class Solution:
    def intersect(self, quadTree1, quadTree2):
        a, b = quadTree1, quadTree2
        if a.isLeaf:
            return a if a.val else b
        if b.isLeaf:
            return b if b.val else a
        merge = self.intersect
        tl = merge(a.topLeft, b.topLeft)
        tr = merge(a.topRight, b.topRight)
        bl = merge(a.bottomLeft, b.bottomLeft)
        br = merge(a.bottomRight, b.bottomRight)
        if (
            tl.isLeaf
            and tr.isLeaf
            and bl.isLeaf
            and br.isLeaf
            and tl.val == tr.val == bl.val == br.val
        ):
            return tl
        return Node(True, False, tl, tr, bl, br)
```

## C++ 与 Java 的实现细节

任一子树是叶子就能短路。真叶子覆盖整个象限，假叶子保留另一棵树。四个结果都是同值叶子时合并为一个。结果会复用输入节点，耗时与实际访问的节点数成正比，递归栈 O(h)。

### C++

```cpp
class Solution {
public:
    Node* intersect(Node* quadTree1, Node* quadTree2) {
        Node* a = quadTree1;
        Node* b = quadTree2;
        if (a->isLeaf) return a->val ? a : b;
        if (b->isLeaf) return b->val ? b : a;
        Node* tl = intersect(a->topLeft, b->topLeft);
        Node* tr = intersect(a->topRight, b->topRight);
        Node* bl = intersect(a->bottomLeft, b->bottomLeft);
        Node* br = intersect(a->bottomRight, b->bottomRight);
        if (tl->isLeaf && tr->isLeaf && bl->isLeaf && br->isLeaf && tl->val == tr->val &&
            tl->val == bl->val && tl->val == br->val)
            return tl;
        return new Node(false, false, tl, tr, bl, br);
    }
};
```

### Java

```java
class Solution {
    public Node intersect(Node quadTree1, Node quadTree2) {
        Node a = quadTree1;
        Node b = quadTree2;
        if (a.isLeaf) return a.val ? a : b;
        if (b.isLeaf) return b.val ? b : a;
        Node tl = intersect(a.topLeft, b.topLeft);
        Node tr = intersect(a.topRight, b.topRight);
        Node bl = intersect(a.bottomLeft, b.bottomLeft);
        Node br = intersect(a.bottomRight, b.bottomRight);
        if (tl.isLeaf && tr.isLeaf && bl.isLeaf && br.isLeaf && tl.val == tr.val && tl.val == bl.val
            && tl.val == br.val)
            return tl;
        return new Node(false, false, tl, tr, bl, br);
    }
}
```

## 本地复核

基础解 通过 2 + 46 组、对照解 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
