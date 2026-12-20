# 229. 多数元素 II

[力扣中国站原题](https://leetcode.cn/problems/majority-element-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/majority-element-ii/submissions/764043016/)已核对 102/102 个用例。运行时间 5 ms，击败 **77.84%**，内存 22 MB，击败 90.72%。 [查看同语言对比](../../官方判题.md)

找出出现次数严格超过数组长度三分之一的所有值。

## 两名候选的多数投票

保存两名候选及剩余票数。新数与两者都不同时，优先使用空位，若无空位就与两名候选各抵消一票。最终重新统计候选的实际次数。

## 为什么成立

每次抵消都移除三个互不相同的值，真高频值最多损失一票。原先超过三分之一的值在删除后仍超过剩余元素的三分之一，因此必在最终候选中。

## Python 3 实现

```python
class Solution:
    def majorityElement(self, nums):
        a = b = None
        p = q = 0
        for x in nums:
            if x == a:
                p += 1
            elif x == b:
                q += 1
            elif not p:
                a, p = x, 1
            elif not q:
                b, q = x, 1
            else:
                p -= 1
                q -= 1
        return [v for v in (a, b) if v is not None and nums.count(v) > len(nums) // 3]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

先比较已有候选再填空位，避免两个位置记录同一个值。最后要用实际次数复核。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 计数 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
