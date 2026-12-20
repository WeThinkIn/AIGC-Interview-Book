# LCR 140. 训练计划 II

[力扣中国站原题](https://leetcode.cn/problems/lian-biao-zhong-dao-shu-di-kge-jie-dian-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

返回链表中从末尾数第 cnt 个节点。

## 让两个指针保持 cnt 个节点的距离

快指针从表头先走 cnt 步，再与慢指针同步前进。快指针变为空时返回慢指针。

## 为什么成立

快指针领先的距离不随同步移动改变。它到达链表之后的位置时，慢指针到末尾含自身刚好还有 cnt 个节点。

## Python 3 实现

```python
class Solution:
    def trainingPlan(self, head, cnt):
        ahead = head
        for _ in range(cnt):
            ahead = ahead.next
        while ahead:
            head, ahead = head.next, ahead.next
        return head
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目保证 cnt 合法。当 cnt 等于链表长度时，同步阶段不执行，直接返回原表头。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 双指针

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
