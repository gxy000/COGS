DECOMPOSE_CHART_INCONTEXT_EXAMPLE = (f"(Question: How many times has the satisfied rate been above 25?) = (identification: satisfied rate of each year) + (comparison: each instance > 25) + (count: number of instances where satisfied rate > 25)\n"
                                     f"(Question: Is the following statement True or False? gen x have experienced a steeper population increase than baby boomers did between 1990 and 2015.) = (identification: gen x’s population increase curve) + (identification: baby boomers increase curve) + (comparison: Which one has a steeper curve) + (fact_checking: Given the finding from the previous step, is the statement true?)\n"
                                     f"(Question: if a multi-college district served 10,000 students, how many students were determined eligible using efc criteria?) = (identification: percentage of student were determined eligible using efc criteria in a multi-college district) + (calculation: number of student based on that percentage)\n"
                                     f"(Question: if the actual Avg ACA Premium in 2017 had turned out to be 5, 000, and the +30% label accurately reflected the difference compared to the Low Est. projection for that hypothetical $5,000 value, what would be the implied Avg Individual Mrkt Premium Without ACA - Low Est.- in 2017?) = (Identification: Avg ACA Premium in 2017) + (identification: +30% label that reflected the difference of Avg ACA Premium in 2017 compared to Low Est) + (Calculation: implied Low Est value based on given 30 difference and hypothetical 5000 ACA Premium)\n"
                                     )

DECOMPOSE_WEB_INCONTEXT_EXAMPLE = (f"(Question: what is the content of the button next to the button named 'Register for an Event'?) = (identification: the button named 'Register for an Event') + (spatial_relation: find the button next to the identified button) + (content: the content of the button)\n"
                                   f"(Question: How many subway lines are experiencing delays according to the Service Status?) = (identification: find the delays label) + (spatial_relation: find the subway lines icons under delay label) + (count: how many subway lines icons are under delay label)\n"
                                   )

CLEANUP_CHART_EXAMPLE = """
            Example 1
            Input that contains 2 observation subquestions: 2 identification questions, followed by 1 reasoning subquestions: 1 comparison question whose answers are based on the previous 2 observation questions:
            {"Question": "What were the values for 'South Atlantic' and 'Pacific' in 2013, and which one had a higher value?",
            "Concise question": "Which region ('South Atlantic' or 'Pacific') had a higher value in 2013?",
            "Answer": "Step 1: Identify the value for 'South Atlantic' in 2013 from `y[0]`: 39.0. Step 2: Identify the value for 'Pacific' in 2013 from `y[1]`: 13.0. Step 3: Compare the two values: 39.0 > 13.0. Therefore, 'South Atlantic' had a higher value.",
            "Final Answer": "'South Atlantic'"
            }
            Output:
            ```json
            {
              "observation_subquestions": [
                {
                  "question": "What was the value for 'South Atlantic' in 2013?",
                  "answer": "39.0",
                  "type": ["identification_1"]
                },
                {
                  "question": "What was the value for 'Pacific' in 2013?",
                  "answer": "13.0",
                  "type": ["identification_2"]
                },
              ],
              "reasoning_subquestions": [
                {
                  "question": " The value for 'South Atlantic' in 2013 is 39.0, the value for 'Pacific' in 2013 is 13.0. Which region had a higher value in 2013, 'South Atlantic' or 'Pacific'?",
                  "answer": "South Atlantic",
                  "type": ["identification_1", "identification_2", "comparison_1"]
                }
              ],
              "concise_question": {
                "question": "Which region ('South Atlantic' or 'Pacific') had a higher value in 2013?",
                "answer": "'South Atlantic'",
                "type": ["identification_1", "identification_2", "comparison_1"]
              }
            }
            Example2
            Input:
            {
            "Question": “What is the position of the legend, and how many columns does it have?”,
            "Concise question": “How many columns does the legend have?",
            "Answer": "Step 1: The
            Output:
            None
            
            Now extract the information from the following string:
        """

CLEANUP_WEB_EXAMPLE="""
                    Example 1
                    Input that contains 1 observation subquestions: 1 identification questions, \
                    followed by 1 reasoning subquestions: 1 spatial location question whose answers are based on the previous 1 observation questions:
                    input:
                    {
                      1: {
                            "Question": "Identify the achievement icon with a bull and ribbon. What is the text below this icon? Based on this achievement, what other achievement is displayed next to it?",
                            "Concise question": "What other achievement is displayed next to the 'Challenge Accepted' achievement?",
                            "Answer": "Step 1: The achievement icon with a bull and ribbon is labeled 'Challenge Accepted'. Step 2: Next to this achievement, there is another achievement icon with a coffee cup labeled 'Afternoon Boost'.",
                            "Final Answer": "Afternoon Boost"
                          }
                    }
                    corresponding output:
                    ```json
                    {
                      "observation_subquestions": [
                        {
                          "question": "Identify the achievement icon with a bull and ribbon. What is the text below this icon?",
                          "answer": "Challenge Accepted",
                          "type": "identification"
                        },
                        ...
                      ],
                      "reasoning_subquestions": [
                        {
                          "question": "what other achievement is displayed next to the 'Challenge Accepted' achievement?",
                          "answer": "Afternoon Boost",
                          "type": "<spatialrelation, identification>"
                        },
                        ...
                      ],
                      "concise_question": {
                        "question": "What other achievement is displayed next to the 'Challenge Accepted' achievement?",
                        "answer": "Afternoon Boost"
                        "type": "<spatialrelation, identification>"
                      }
                    }
                    ```
                    
                    Now extract the information from the following string:
                   """

DECOMPOSE_INCONTEXT_EXAMPLE = {
    "chart": DECOMPOSE_CHART_INCONTEXT_EXAMPLE,
    "web": DECOMPOSE_WEB_INCONTEXT_EXAMPLE
}

CLEANUP_INCONTEXT_EXAMPLE = {
    "chart": CLEANUP_CHART_EXAMPLE,
    "web": CLEANUP_WEB_EXAMPLE
}