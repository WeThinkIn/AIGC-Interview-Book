# LCR 139. 训练计划 I

[力扣中国站原题](https://leetcode.cn/problems/diao-zheng-shu-zu-shun-xu-shi-qi-shu-wei-yu-ou-shu-qian-mian-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

把数组中全部奇数移到偶数之前，不要求保持原有顺序。

## 从两端交换处于错误分区的数字

从两侧向中间扫，跳过左侧已经正确的奇数和右侧已经正确的偶数。如果两端都不正确，就交换它们并同时缩小待处理区间。

## 为什么成立

指针左侧始终都是奇数，右侧始终都是偶数。相遇时剩余的一个元素无论是哪种奇偶性都能恰好处在两组交界处。

## Python 3 实现

```python
class Solution:
    def trainingPlan(self, actions):
        i, j = 0, len(actions) - 1
        while i < j:
            if actions[i] & 1:
                i += 1
            elif not actions[j] & 1:
                j -= 1
            else:
                actions[i], actions[j] = actions[j], actions[i]
                i += 1
                j -= 1
        return actions
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

此方法原地修改输入，不保证同一分组内的元素还保留原顺序。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
