# 228. 汇总区间

简单 · 算法 · [原题](https://leetcode.cn/problems/summary-ranges/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../227/README.md) · [下一题](../229/README.md)

将严格递增的整数数组写成最少数量的连续区间。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/summary-ranges/submissions/764042964/) | 34/34 | 0 ms | 100.00% | 19.2 MB | 14.31% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 扫描最大连续整数段

以第一个未处理元素开段，连续推进到下一个值不再相邻为止。单值直接输出，其余写成首尾范围。

### 为什么成立

两个不连续的数若放入同一区间，就会包含数组中不存在的数字。每个断点都必须分段，而断点之间只用一段即可覆盖。

时间复杂度为 `O(n)，按定宽整数计`，辅助空间为 `O(1)，不计输出`。

### 边界条件

空数组返回空列表。检查下一项之前先确认它确实存在。

### Python 3

```python
class Solution:
    def summaryRanges(self, nums):
        out = []
        i = 0
        while i < len(nums):
            start = nums[i]
            while i + 1 < len(nums) and nums[i + 1] == nums[i] + 1:
                i += 1
            end = nums[i]
            out.append(str(start) if start == end else f"{start}->{end}")
            i += 1
        return out
```

## C++ 与 Java 的实现细节

区间以第一个非连续位置为界。比较相邻数前提升到 64 位，单元素区间只输出一个值。时间 O(n)，除结果外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<string> summaryRanges(vector<int>& nums) {
        vector<string> out;
        for (int i = 0; i < nums.size();) {
            int first = nums[i++];
            while (i < nums.size() && (long long)nums[i] - nums[i - 1] == 1)
                ++i;
            string t = to_string(first);
            if (first != nums[i - 1]) t += "->" + to_string(nums[i - 1]);
            out.push_back(t);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<String> summaryRanges(int[] nums) {
        List<String> out = new ArrayList<>();
        for (int i = 0; i < nums.length;) {
            int first = nums[i++];
            while (i < nums.length && (long) nums[i] - nums[i - 1] == 1)
                ++i;
            String t = Integer.toString(first);
            if (first != nums[i - 1]) t += "->" + nums[i - 1];
            out.add(t);
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
