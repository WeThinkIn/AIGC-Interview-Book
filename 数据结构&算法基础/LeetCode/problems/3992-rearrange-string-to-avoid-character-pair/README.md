# 3992. 重新排列字符串以避免字符对

[力扣中国站原题](https://leetcode.cn/problems/rearrange-string-to-avoid-character-pair/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/3901-4000.md)

重排字符串，使所有指定字母 y 都出现在所有指定字母 x 之前。

## 先集中所有 y，再保留其余字符的原序

统计 y 的数量并放到字符串开头，再追加去掉全部 y 后的剩余字符。

## 为什么成立

两段合并后每种字符的出现次数不变。因为 x 与 y 互不相同，所有 x 必定位于第二段，满足顺序约束。

## Python 3 实现

```python
class Solution:
    def rearrangeString(self, s, x, y):
        return y * s.count(y) + s.replace(y, "")
```

时间为 O(n)，辅助空间为 O(n) 拼接缓冲。

## 边界与验证

题面允许任意可行排列，不需要对其他字符排序。若其中一种字母不存在，顺序条件自动成立。

本地通过 3 组公开输入和 85 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
