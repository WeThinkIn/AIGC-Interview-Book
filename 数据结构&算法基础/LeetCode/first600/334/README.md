# 334. 递增的三元子序列

中等 · 算法 · [原题](https://leetcode.cn/problems/increasing-triplet-subsequence/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../333/README.md) · [下一题](../335/README.md)

判断是否存在下标递增且数值也严格递增的三个元素。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/increasing-triplet-subsequence/submissions/764044983/) | 89/89 | 13 ms | 91.73% | 38.1 MB | 72.74% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 维护递增子序列的两个最小尾值

保存长度一和长度二的递增子序列所能达到的最小末尾。每个数尽量更新较短序列，若比两个末尾都大就已找到第三个元素。

### 为什么成立

第二个尾值被写入时总有一个更早且更小的前驱。即使后来第一个尾值改变，这个历史前驱仍然存在。任何大于第二个尾值的新数都能接在这对元素之后。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

相等的值只能替换已有尾值，不能增长序列，因此前两个判断都包含等号。

### Python 3

```python
class Solution:
    def increasingTriplet(self, nums):
        first = second = float("inf")
        for x in nums:
            if x <= first:
                first = x
            elif x <= second:
                second = x
            else:
                return True
        return False
```

## C++ 与 Java 的实现细节

保留长度为一和二的严格递增子序列能达到的最小末项。相等的值只能替换，出现严格大于第二项的数才构成三元组。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    bool increasingTriplet(vector<int>& nums) {
        int first = INT_MAX, second = INT_MAX;
        for (int x : nums) {
            if (x <= first)
                first = x;
            else if (x <= second)
                second = x;
            else
                return true;
        }
        return false;
    }
};
```

### Java

```java
class Solution {
    public boolean increasingTriplet(int[] nums) {
        int first = Integer.MAX_VALUE, second = Integer.MAX_VALUE;
        for (int x : nums) {
            if (x <= first)
                first = x;
            else if (x <= second)
                second = x;
            else
                return true;
        }
        return false;
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
