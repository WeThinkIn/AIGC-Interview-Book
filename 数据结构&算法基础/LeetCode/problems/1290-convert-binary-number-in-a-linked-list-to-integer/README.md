# 1290. 二进制链表转整数

[力扣中国站原题](https://leetcode.cn/problems/convert-binary-number-in-a-linked-list-to-integer/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

将每个节点表示一个二进制位的单向链表转成整数，表头是最高位。

## 沿链表从高位到低位累积二进制值

依次遍历节点，用当前结果乘二再加上新位。

## 为什么成立

每读取一个新位，原有各位对应的权值都要扩大两倍，新的最低位恰好贡献当前节点值。

## Python 3 实现

```python
class Solution:
    def getDecimalValue(self, head):
        ans = 0
        while head:
            ans = ans * 2 + head.val
            head = head.next
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

节点数不超过三十，整数位宽有限。前导零可以直接参与运算。

本地通过 2 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
