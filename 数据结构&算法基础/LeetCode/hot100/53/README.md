# 53. 最大子数组和

Hot 100 · 第 13 题 · 普通数组

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-subarray/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../76/README.md) · [下一题](../56/README.md)

找出非空连续子数组的最大元素和。

**数据范围与要求**　数组含 1 到 100,000 项，元素在 −10,000 到 10,000 之间。所选区间不能空，全部为负数时答案也是负数。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[基础解](Solution.java)。时间击败率并列最高，按内存击败率选出。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764027385/) | 210/210 | 22 ms | 98.74% | 30.7 MB | 95.69% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764232197/) | 210/210 | 24 ms | 97.92% | 30.7 MB | 89.83% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764169565/) | 210/210 | 0 ms | 100.00% | 70 MB | 94.07% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764232238/) | 210/210 | 2 ms | 37.72% | 70 MB | 93.92% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764169608/) | 210/210 | 1 ms | 100.00% | 75.6 MB | 89.82% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764232291/) | 210/210 | 1 ms | 100.00% | 75.9 MB | 44.28% |

</div>

## 只保留以当前位置结尾的最佳和

读到 x 时，要么延长前一段，要么从 x 重新开始。如果上一段的最佳和不大于零，带上它不会使未来结果更好，直接丢掉。

### 手推一例

输入为 `nums = [-4,5,-2,6,-9]`。

输出 `9`。

前缀 −4 只会拖累后面的和，读到 5 时重新开始。随后加上 −2 和 6 仍能得到 9。末项 −9 会让当前和降为零，保留先前的最大值。

### 为什么成立

所有在当前位置结束的非空区间都来自上述两类。取较大者保留局部最优，再在所有右端点之间取最大值，即为全局最优。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

用首元素初始化答案。若全是负数，把答案初始化为零就相当于非法选择空区间。

### 如何选解法

只求最大和时，维护上一段的最优结尾就够了。若还要返回区间，最小前缀和的下标直接给出起点前一位。必须先结算当前位置再更新最小前缀，否则在全负数组上会误选和为 0 的空区间。

### Python 3 · 基础解

```python
class Solution:
    def maxSubArray(self, nums: list[int]) -> int:
        best = nums[0]
        total = 0
        for value in nums:
            total = value if total <= 0 else total + value
            if total > best:
                best = total
        return best
```

## Python 3 · 维护当前终点之前的最小前缀和

固定子数组右端后，只需减去它之前最小的前缀和。先更新答案再更新最小值，保证左端在右端之前，避免全负数组误选空区间。时间 O(n)，辅助空间 O(1)。

### Python 3 · 对照解

```python
from itertools import accumulate


class Solution:
    def maxSubArray(self, nums: list[int]) -> int:
        best = nums[0]
        least = 0
        for total in accumulate(nums):
            if total - least > best:
                best = total - least
            if total < least:
                least = total
        return best
```

## C++ 与 Java 的实现细节

以当前位置结尾的最大和只需要考虑前一段是否有正贡献。全局答案从首个元素初始化，避免全负数组误选空和。时间 O(n)，空间 O(1)。

### C++ · 基础解

```cpp
class Solution {
public:
    int maxSubArray(vector<int>& nums) {
        int best = nums[0], end = 0;
        for (int x : nums) {
            end = x + max(0, end);
            best = max(best, end);
        }
        return best;
    }
};
```

## C++ · 维护当前终点之前的最小前缀和

固定子数组右端后，只需减去它之前最小的前缀和。先更新答案再更新最小值，保证左端在右端之前，避免全负数组误选空区间。时间 O(n)，辅助空间 O(1)。

### C++ · 对照解

```cpp
class Solution {
public:
    int maxSubArray(vector<int>& nums) {
        int best = nums[0], least = 0, prefix = 0;
        for (int x : nums) {
            prefix += x;
            best = max(best, prefix - least);
            least = min(least, prefix);
        }
        return best;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int maxSubArray(int[] nums) {
        int best = nums[0], end = 0;
        for (int x : nums) {
            end = x + Math.max(0, end);
            best = Math.max(best, end);
        }
        return best;
    }
}
```

## Java · 维护当前终点之前的最小前缀和

固定子数组右端后，只需减去它之前最小的前缀和。先更新答案再更新最小值，保证左端在右端之前，避免全负数组误选空区间。时间 O(n)，辅助空间 O(1)。

### Java · 对照解

```java
class Solution {
    public int maxSubArray(int[] nums) {
        int best = nums[0], least = 0, prefix = 0;
        for (int x : nums) {
            prefix += x;
            best = Math.max(best, prefix - least);
            least = Math.min(least, prefix);
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 3,279 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 53` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
