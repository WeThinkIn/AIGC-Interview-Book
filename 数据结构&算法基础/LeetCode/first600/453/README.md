# 453. 最小操作次数使数组元素相等

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../452/README.md) · [下一题](../454/README.md)

每次让除一个元素之外的所有元素加一，求让数组相等的最少次数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements/submissions/764050224/) | 87/87 | 6 ms | 48.35% | 20.5 MB | 16.10% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 每次操作等价于单独减一

同时给全体元素减一不会改变元素之间的差距，所以每步可以看成只将被排除的那个值减一。把所有元素减到原最小值即可。

### 为什么成立

仅允许减一时，最终公共值不可能高于原最小值。公共值越低总操作越多，故取原最小值达到下界，次数为每个数超出的总和。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

允许负数。所有元素本来就相等时无需操作。

### Python 3

```python
class Solution:
    def minMoves(self, nums):
        return sum(nums) - len(nums) * min(nums)
```

## C++ 与 Java 的实现细节

同时增加其余 n−1 个数，对相对差值的影响等价于只减少一个数。把所有数降至初始最小值即可得到步数下界并达到它。累加时扩展到 64 位，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int minMoves(vector<int>& nums) {
        int low = nums[0];
        long long s = 0;
        for (int x : nums) {
            low = min(low, x);
            s += x;
        }
        return (int)(s - (long long)low * (int)nums.size());
    }
};
```

### Java

```java
class Solution {
    public int minMoves(int[] nums) {
        int low = nums[0];
        long s = 0;
        for (int x : nums) {
            low = Math.min(low, x);
            s += x;
        }
        return (int) (s - (long) low * (int) nums.length);
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
