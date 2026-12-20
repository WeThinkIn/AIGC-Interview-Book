# 725. 分隔链表

[力扣中国站原题](https://leetcode.cn/problems/split-linked-list-in-parts/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/split-linked-list-in-parts/submissions/764155304/)已核对 43/43 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.4 MB，击败 50.87%。 [查看同语言对比](../../官方判题.md)

把单链表切成 k 段，前面各段不短于后面，任意两段的长度差至多为一。

## 把余数平均分给最靠前的几段

先统计节点总数，除以 k 得到每段基本长度和余数。前面余数个部分各多分一个节点，走到段尾后保存下一段开头并切断连接。

## 为什么成立

商和余数唯一决定长度分配。各段相邻取自原链表，断开段尾后既不会共享节点，也不会改变节点原有次序。

## Python 3 实现

```python
class Solution:
    def splitListToParts(self, head, k):
        size = 0
        p = head
        while p:
            size += 1
            p = p.next
        width, extra = divmod(size, k)
        out = []
        for i in range(k):
            out.append(head)
            count = width + (i < extra)
            if not count:
                continue
            for _ in range(count - 1):
                head = head.next
            head.next, head = None, head.next
        return out
```

时间为 O(n+k)，辅助空间为 O(1) 不计结果。

## 边界与验证

当 k 大于链表长度时，后面会出现空段。结果数组仍须包含 k 个元素。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
