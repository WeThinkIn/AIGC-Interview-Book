# 53. 最大子数组和

中等 · 算法 · [原题](https://leetcode.cn/problems/maximum-subarray/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../52/README.md) · [下一题](../54/README.md)

找出非空连续子数组的最大元素和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764027385/) | 210/210 | 22 ms | 98.74% | 30.7 MB | 95.69% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764169565/) | 210/210 | 0 ms | 100.00% | 70 MB | 94.07% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-subarray/submissions/764169608/) | 210/210 | 1 ms | 100.00% | 75.6 MB | 89.82% |

</div>

## 只保留以当前位置结尾的最佳和

读到 x 时，要么延长前一段，要么从 x 重新开始。如果上一段的最佳和不大于零，带上它不会使未来结果更好，直接丢掉。

### 为什么成立

所有在当前位置结束的非空区间都来自上述两类。取较大者保留局部最优，再在所有右端点之间取最大值，即为全局最优。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

用首元素初始化答案。若全是负数，把答案初始化为零就相当于非法选择空区间。

### Python 3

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

## C++ 与 Java 的实现细节

以当前位置结尾的最大和只需要考虑前一段是否有正贡献。全局答案从首个元素初始化，避免全负数组误选空和。时间 O(n)，空间 O(1)。

### C++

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

### Java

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

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
