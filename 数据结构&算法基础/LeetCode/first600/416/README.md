# 416. 分割等和子集

中等 · 算法 · [原题](https://leetcode.cn/problems/partition-equal-subset-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../415/README.md) · [下一题](../417/README.md)

判断一组正整数能否被分成两个元素和相等的子集。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/partition-equal-subset-sum/submissions/764030786/) | 150/150 | 1 ms | 99.41% | 19 MB | 93.57% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用整数的每一位表示一个可达和

总和为奇数直接失败。设目标 T 为总和的一半，初始只有位 0 为一。遇到 x 时，把旧位集合左移 x 位再和原集合按位或，最后仅保留 0 到 T 的位。

### 为什么成立

旧位对应不选 x 的方案，左移位对应恰好加入一次 x 的方案。每轮都从旧集合生成两个分支，不会把同一个数重复使用。因为数为正，超出目标的位不可能再次回落。

时间复杂度为 `O(n·⌈T/w⌉) 字操作`，辅助空间为 `O(⌈T/w⌉) 个机器字`。

### 边界条件

Python 整数支持任意长度，位移不是固定代价。若把每个底层数字块的位数记作 w，工作量随目标的位集合长度增长。

### Python 3

```python
class Solution:
    def canPartition(self, nums):
        total = sum(nums)
        if total % 2:
            return False
        target = total // 2
        mask = (1 << (target + 1)) - 1
        reached = 1
        for x in nums:
            reached = (reached | (reached << x)) & mask
            if reached >> target:
                return True
        return False
```

## C++ 与 Java 的实现细节

第 j 位表示能否拼出和 j，加入 x 时合并原位集与左移 x 位的副本。C++ 使用题目上限 10000 的位集，Java 逐个 64 位字从高到低更新。位集宽度为 W 时，空间 O(⌈W/64⌉)，时间 O(n⌈W/64⌉)。

### C++

```cpp
class Solution {
public:
    bool canPartition(vector<int>& nums) {
        int total = accumulate(nums.begin(), nums.end(), 0);
        if (total % 2) return false;
        int goal = total / 2;
        bitset<10001> reachable;
        reachable.set(0);
        for (int x : nums) {
            reachable |= reachable << x;
            if (reachable[goal]) return true;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean canPartition(int[] nums) {
        int total = 0;
        for (int x : nums) total += x;
        if (total % 2 != 0)
            return false;
        int target = total / 2;
        long[] bits = new long[1 + (target >> 6)];
        bits[0] = 1L;
        for (int x : nums) {
            int words = x >>> 6, shift = x & 63;
            for (int i = bits.length - 1; i >= words; i--) {
                long z = bits[i - words] << shift;
                if (shift != 0 && i > words)
                    z |= bits[i - words - 1] >>> (64 - shift);
                bits[i] |= z;
            }
            if ((bits[target >>> 6] & (1L << (target & 63))) != 0)
                return true;
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 11 组、Java 通过 2 + 11 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
