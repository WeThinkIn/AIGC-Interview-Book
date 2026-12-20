# 556. 下一个更大元素 III

[力扣中国站原题](https://leetcode.cn/problems/next-greater-element-iii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/next-greater-element-iii/submissions/764054802/)已核对 39/39 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 80.00%。 [查看同语言对比](../../官方判题.md)

用原数位组成严格更大的最小 32 位整数。

## 求十进制数位的下一排列

从右向左越过不增后缀，找到可以增大的最靠右位置。换入后缀中刚好比它大的数位，再反转后缀。

## 为什么成立

不增后缀已经是这些数位的最大排列。改变最右可变位，且只增到最小可选值，可保持前缀最小。交换后后缀仍不增，反转即可使它最小。

## Python 3 实现

```python
class Solution:
    def nextGreaterElement(self, n):
        s = list(str(n))
        i = len(s) - 2
        while i >= 0 and s[i] >= s[i + 1]:
            i -= 1
        if i < 0:
            return -1
        j = len(s) - 1
        while s[j] <= s[i]:
            j -= 1
        s[i], s[j] = s[j], s[i]
        s[i + 1 :] = s[i + 1 :][::-1]
        ans = int("".join(s))
        return ans if ans < 1 << 31 else -1
```

时间为 O(d)，d 为位数，辅助空间为 O(d)。

## 边界与验证

没有上升相邻对时不存在下一个排列。构造成功后还需检查有符号整数上限。

本地通过 2 组公开输入和 22 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
