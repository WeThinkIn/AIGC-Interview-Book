# 1894. 找到需要补充粉笔的学生编号

[力扣中国站原题](https://leetcode.cn/problems/find-the-student-that-will-replace-the-chalk/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

学生按顺序循环消耗粉笔，求第一个无法完成本次消耗的学生编号。

## 先扣除完整循环再扫描剩余粉笔

用初始粉笔数对整轮消耗量取余，再按顺序检查余额是否足够当前学生使用。

## 为什么成立

每个完整循环都消耗相同总量并回到同一个学生。余额小于整轮用量，所以最后从头扫描至多一轮就一定会发现不够的时刻。

## Python 3 实现

```python
class Solution:
    def chalkReplacer(self, chalk, k):
        k %= sum(chalk)
        for i, x in enumerate(chalk):
            if k < x:
                return i
            k -= x
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

当前数量恰好等于需求时仍能完成本次操作，下一位才需要补充。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 前缀和 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
