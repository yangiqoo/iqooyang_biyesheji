#include "pwm.h"
#include "stdio.h"
#include "string.h"
TIM_HandleTypeDef a; 
TIM_OC_InitTypeDef b;

void pwm_gpio_init(){
	
	__HAL_RCC_GPIOF_CLK_ENABLE(); 
	GPIO_InitTypeDef aa;
	
	aa.Mode = GPIO_MODE_AF_PP;
	aa.Pin = GPIO_PIN_9;
	aa.Pull = GPIO_PULLUP;
	aa.Speed = GPIO_SPEED_FREQ_HIGH;
	aa.Alternate  = GPIO_AF9_TIM14;
	HAL_GPIO_Init(GPIOF,&aa);
	
}

void pwm_init(){
	
		pwm_gpio_init();
		
		
		__HAL_RCC_TIM14_CLK_ENABLE();
    
    a.Instance               = TIM14;
    a.Init.Prescaler         = 84 - 1;           // 84MHz / 84 = 1MHz (1us)
    a.Init.CounterMode       = TIM_COUNTERMODE_UP;
    a.Init.Period            = 20000 - 1;         // 1MHz / 1000 = 1kHz PWM频率
    a.Init.ClockDivision     = TIM_CLOCKDIVISION_DIV1;
    a.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_ENABLE;
    HAL_TIM_PWM_Init(&a);
	
	
	
		
		b.OCMode       = TIM_OCMODE_PWM1;
    b.Pulse        = 19999;                        
    b.OCPolarity   = TIM_OCPOLARITY_HIGH;      
    b.OCFastMode   = TIM_OCFAST_DISABLE;
		
		
    HAL_TIM_PWM_ConfigChannel(&a, &b, TIM_CHANNEL_1);

    
    //HAL_TIM_PWM_Start(&a, TIM_CHANNEL_1);
}


void set_pwm_level(uint16_t duty){
		
    __HAL_TIM_SET_COMPARE(&a, TIM_CHANNEL_1, duty);

}

char buffer='0';
uint16_t led_state;
uint16_t led_light_level=0;

void led_control(char command){
	
	if(command == buffer)
		return;
	
	buffer = command;
	
	if(command == 'a'&&led_state == 0){//开
		printf("open\n");
		led_state = 1;
		HAL_TIM_PWM_Start(&a, TIM_CHANNEL_1);
		return;
	}
	if(command == 'b'&&led_state == 1){//关
		printf("off\n");
		led_state = 0;
		HAL_TIM_PWM_Stop(&a, TIM_CHANNEL_1);
		return;
	}
	
	if(command == 'c' && led_state == 1){//增亮
		printf("big\n");
		if(led_light_level >=2500)
			led_light_level=0;
		led_light_level+=500;
		set_pwm_level(led_light_level);
	
	}
	
		if(command == 'd' && led_state == 1){//变暗
			printf("small\n");
		if(led_light_level <=0)
			led_light_level=2500;
		led_light_level-=500;
		set_pwm_level(led_light_level);
	
	}
	
}