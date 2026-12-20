# 985. 查询后的偶数和

[力扣中国站原题](https://leetcode.cn/problems/sum-of-even-numbers-after-queries/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

依次对某个位置加上给定增量，返回每次操作后数组的偶数之和。

## 仅更新被修改元素的偶数贡献

预先求一次偶数和。每次变化先移除旧元素原来的贡献，再写入新值并判断是否需要加回。

## 为什么成立

每个查询只改变一个位置，其他位置对总和的贡献不变，替换这一项就完成了总和更新。

## Python 3 实现

```python
class Solution:
    def sumEvenAfterQueries(self, nums, queries):
        total = sum(x for x in nums if x % 2 == 0)
        out = []
        for v, i in queries:
            old = nums[i]
            if old % 2 == 0:
                total -= old
            nums[i] += v
            if nums[i] % 2 == 0:
                total += nums[i]
            out.append(total)
        return out
```

时间为 O(n+q)，辅助空间为 O(1)，不含输出。

## 边界与验证

原地修改输入以保留上次查询的结果。负偶数同样要计入。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
