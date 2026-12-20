# 1652. 拆炸弹

[力扣中国站原题](https://leetcode.cn/problems/defuse-the-bomb/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

将每项替换为原数组中接下来或之前指定数量的元素之和。

## 在循环数组上移动固定长度求和窗口

根据 k 的正负确定第一个窗口的起点，宽度取绝对值。每次向右移动一格，扣除旧左端并加入新右端，所有下标按数组长度取模。

## 为什么成立

无论选取前方还是后方，当前下标增加一时对应求和区间也整体右移一格。相邻窗口其余位置相同，因此增量更新准确。

## Python 3 实现

```python
class Solution:
    def decrypt(self, code, k):
        n = len(code)
        if not k:
            return [0] * n
        start = 1 if k > 0 else n + k
        width = abs(k)
        total = sum(code[(start + j) % n] for j in range(width))
        ans = []
        for i in range(n):
            ans.append(total)
            total += code[(start + i + width) % n] - code[(start + i) % n]
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

k 为零时全部返回零。始终读取原数组，避免前面已经算出的值影响后续结果。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
